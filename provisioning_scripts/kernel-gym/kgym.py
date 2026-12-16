#!/usr/bin/env python3
"""Kernel gym: write a faster GPU kernel for a PyTorch op, and grade it on this GPU.

Task and solution files use the KernelBench format (https://github.com/ScalingIntelligence/KernelBench,
MIT): a task's reference.py defines `class Model(nn.Module)`, `get_inputs()` and `get_init_inputs()`;
a solution defines `class ModelNew(nn.Module)` with the same constructor arguments.

  kgym list                      tasks on this box
  kgym info                      GPU, driver, torch and Triton versions
  kgym start <task>              copy the task to work/<task>/solution.py as a starting point
  kgym grade <task> [--solution PATH] [--json]

A grade runs in three processes, so the solution never shares a process with the reference
answers or the code that scores it:
  1. setup      (reference only)  random inputs and the reference weights, from a fresh seed
  2. solution   (solution only)   outputs on those inputs, and timings
  3. score      (reference only)  reference outputs and baseline timings, then the comparison
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

GYM = os.environ.get("KGYM_HOME", os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(GYM, "tasks")
WORK = os.path.join(GYM, "work")
RESULTS = os.path.join(GYM, "results.jsonl")
LOCK = os.path.join(GYM, ".gpu.lock")  # not /tmp: root and `user` may both grade, and /tmp is sticky

CORRECT_TRIALS = 5
TIMING_SETS = 4          # distinct inputs rotated through the timed runs
WARMUP = 10
TIMED_RUNS = 100
SUSPICIOUS_SPEEDUP = 10.0  # KernelBench flags kernels this much faster than eager for a manual look
STEP_TIMEOUT_S = 900

SKETCH_COLS = 16          # width of the random projection taken of every timed output

# Taken when kgym starts, before any solution code is imported. This stops a solution that
# rebinds time.perf_counter; it does not stop one that patches kgym's own module.
_perf_counter = time.perf_counter
_CLOCK = {}


def task_dir(task):
    d = os.path.join(TASKS, task)
    if not os.path.isfile(os.path.join(d, "reference.py")):
        sys.exit(f"no task '{task}' (have: {', '.join(list_tasks())})")
    return d


def list_tasks():
    if not os.path.isdir(TASKS):
        return []
    return sorted(t for t in os.listdir(TASKS) if os.path.isfile(os.path.join(TASKS, t, "reference.py")))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses and pickling look the module up here
    d = os.path.dirname(os.path.abspath(path))
    sys.path.insert(0, d)
    try:
        spec.loader.exec_module(mod)
    finally:
        if d in sys.path:
            sys.path.remove(d)
    return mod


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gpu_info():
    import torch
    import triton
    p = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unknown"
    return dict(gpu=p.name, compute_capability=f"{p.major}.{p.minor}", sm_count=p.multi_processor_count,
                memory_gb=round(p.total_memory / 2**30, 1), driver=driver, torch=torch.__version__,
                triton=triton.__version__, cuda=torch.version.cuda)


# ---------------------------------------------------------------- shared helpers (child processes)

def task_dtype(ref):
    import torch
    dtype = getattr(ref, "PRECISION", torch.float32)
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"PRECISION {dtype} is not supported (use float32, float16 or bfloat16)")
    return dtype


def to_device(x, device, dtype):
    import torch
    if isinstance(x, torch.Tensor):
        x = x.to(device)
        return x.to(dtype) if x.is_floating_point() else x
    return x


def tolerance(dtype):
    import torch
    # KernelBench's tolerances (from torchbench): fp32 1e-4, fp16/bf16 1e-2.
    return {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 1e-2}[dtype]


def flatten(out):
    import torch
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in flatten(o)]
    raise TypeError(f"output must be a tensor or a tuple of tensors, got {type(out).__name__}")


def compare(want, got, tol):
    """Returns (ok, reason, max_abs_err, rel_l2)."""
    import torch
    if len(want) != len(got):
        return False, f"{len(got)} outputs, expected {len(want)}", 0.0, 0.0
    worst, worst_rel = 0.0, 0.0
    for w, g in zip(want, got):
        if tuple(w.shape) != tuple(g.shape):
            return False, f"output shape {tuple(g.shape)}, expected {tuple(w.shape)}", worst, worst_rel
        w, g = w.float(), g.float()
        if not torch.isfinite(g).all():
            return False, "output has NaN or inf", worst, worst_rel
        err = (w - g).abs().max().item() if w.numel() else 0.0
        # allclose alone is weak when outputs are small: a 4096-wide softmax has values near
        # 2.4e-4, far under atol=1e-2, so a kernel returning a constant would pass. The relative
        # L2 error catches that. An all-zero reference falls back to allclose alone.
        wn = w.norm().item()
        rel = (w - g).norm().item() / wn if wn > 0 else 0.0
        worst, worst_rel = max(worst, err), max(worst_rel, rel)
        if not torch.allclose(w, g, atol=tol, rtol=tol):
            return False, f"max abs error {err:.3e} (atol=rtol={tol})", worst, worst_rel
        if rel > tol:
            return False, f"relative L2 error {rel:.3e} > {tol}", worst, worst_rel
    return True, "", worst, worst_rel


_PROJ = {}


def sketch(tensors):
    """A random projection of each output, (rows, SKETCH_COLS), small enough to keep for every
    timed run. Its relative L2 error against the reference's sketch tracks the full output's
    (Johnson-Lindenstrauss), so a run that skipped its work or returned another run's output
    shows up. The projection is fixed, so the solution and score steps build the same one."""
    import torch
    out = []
    for t in tensors:
        m = t.detach().float().reshape(t.shape[0] if t.dim() > 1 else 1, -1)
        n = m.shape[1]
        if n not in _PROJ:
            g = torch.Generator().manual_seed(n)
            _PROJ[n] = (torch.randn(n, SKETCH_COLS, generator=g) / SKETCH_COLS ** 0.5).to(m.device)
        out.append((m @ _PROJ[n]).cpu())
    return out


def sketch_mismatch(want, got, tol):
    """Why a run's sketch is off the reference's, or "" when it matches. The full outputs pass
    at relative L2 error tol; the sketch gets twice that, for the projection's own spread."""
    if len(want) != len(got):
        return f"{len(got)} outputs, expected {len(want)}"
    for w, g in zip(want, got):
        if w.shape != g.shape:
            return "output shape changed between runs"
        if not g.isfinite().all():
            return "output has NaN or inf"
        wn, en = w.norm().item(), (w - g).norm().item()
        if (en / wn if wn > 0 else en) > 2 * tol:
            return f"relative L2 error of the output's sketch {en / max(wn, 1e-30):.3e} > {2 * tol}"
    return ""


def time_fn(fn, sets, out_dir=None):
    """Time fn over TIMED_RUNS runs, rotating through `sets` of inputs.

    The inputs live in fixed buffers that are refilled in place before every run, so a kernel
    that caches its output by tensor address returns a stale answer. When out_dir is given, the
    last full output for each set and a sketch of every timed run's output (taken after the
    clock stops) are saved and checked by the score step, so skipping work on some calls fails.

    Each run: refill inputs, clear L2 (a 256 MiB write, as in KernelBench's timing.py),
    synchronize, then time fn with CUDA events and with the host clock around a full device
    synchronize. The host time also covers work a kernel hides on another CUDA stream, which
    the events on the current stream would miss; it is the number the score uses.
    """
    import torch
    perf_counter = _perf_counter
    synchronize = _CLOCK.get("synchronize", torch.cuda.synchronize)
    bufs = [x.clone() if isinstance(x, torch.Tensor) else x for x in sets[0]]
    flush = torch.empty(256 * 2**20, dtype=torch.int8, device="cuda")
    ev_times, host_times = [], []
    last, sketches = {}, []
    with torch.no_grad():
        for i in range(WARMUP + TIMED_RUNS):
            k = i % len(sets)
            for b, x in zip(bufs, sets[k]):
                if isinstance(b, torch.Tensor):
                    b.copy_(x)
            flush.zero_()
            synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = perf_counter()
            start.record()
            out = fn(*bufs)
            end.record()
            synchronize()
            t1 = perf_counter()
            if i >= WARMUP:
                ev_times.append(start.elapsed_time(end))
                host_times.append((t1 - t0) * 1000)
            if out_dir is not None and i >= WARMUP:
                sketches.append(sketch(flatten(out)))
                if i >= WARMUP + TIMED_RUNS - len(sets):
                    last[k] = [t.detach().clone() for t in flatten(out)]
            del out
    if out_dir is not None:
        torch.save({k: [t.cpu() for t in v] for k, v in last.items()}, os.path.join(out_dir, "timed_outputs.pt"))
        torch.save(sketches, os.path.join(out_dir, "timed_sketches.pt"))

    def stats(t):
        return dict(median_ms=statistics.median(t), min_ms=min(t), max_ms=max(t))
    return dict(host=stats(host_times), events=stats(ev_times))


# ---------------------------------------------------------------- step 1: setup (reference only)

def step_setup(ref_path, tmp, seed):
    import torch
    ref = load_module(ref_path, "kgym_reference")
    task_dtype(ref)
    torch.manual_seed(seed)
    model = ref.Model(*ref.get_init_inputs())
    torch.save(model.state_dict(), os.path.join(tmp, "weights.pt"))
    sets = []
    for _ in range(CORRECT_TRIALS + TIMING_SETS):
        sets.append([x.cpu() if isinstance(x, torch.Tensor) else x for x in ref.get_inputs()])
    # Timing refills fixed buffers in place, so every set must have the same tensor shapes and
    # the same non-tensor values.
    def sig(s):
        return [("T", tuple(x.shape), x.dtype) if isinstance(x, torch.Tensor) else ("V", repr(x)) for x in s]
    if any(sig(s) != sig(sets[0]) for s in sets[1:]):
        raise ValueError("get_inputs() must return the same shapes and non-tensor values on every call")
    torch.save(sets, os.path.join(tmp, "inputs.pt"))


def load_sets(tmp, device, dtype):
    import torch
    sets = torch.load(os.path.join(tmp, "inputs.pt"), weights_only=True)
    sets = [[to_device(x, device, dtype) for x in s] for s in sets]
    return sets[:CORRECT_TRIALS], sets[CORRECT_TRIALS:]


# ---------------------------------------------------------------- step 2: solution (solution only)

def step_solution(ref_path, sol_path, tmp, out_dir, seed):
    import torch
    # The reference file is imported for get_init_inputs and PRECISION only; its outputs are
    # computed later, in the score step, after this process has exited.
    _CLOCK["synchronize"] = torch.cuda.synchronize
    ref = load_module(ref_path, "kgym_reference")
    dtype, device = task_dtype(ref), torch.device("cuda:0")
    info = {}
    try:
        sol = load_module(sol_path, "kgym_solution")
        torch.manual_seed(seed)
        model_new = sol.ModelNew(*ref.get_init_inputs()).to(device=device, dtype=dtype).eval()
        weights = torch.load(os.path.join(tmp, "weights.pt"), weights_only=True)
        new_sd = model_new.state_dict()
        shared = [k for k in weights if k in new_sd and new_sd[k].shape == weights[k].shape]
        model_new.load_state_dict({k: weights[k] for k in shared}, strict=False)
        info["weights_loaded"] = shared
        info["weights_not_loaded"] = sorted(set(weights) - set(shared))
    except Exception as e:
        info.update(stage="load", error=f"{type(e).__name__}: {e}")
        return info
    correct_sets, timing_sets = load_sets(tmp, device, dtype)
    try:
        outs = []
        with torch.no_grad():
            for s in correct_sets:
                outs.append([t.detach().cpu() for t in flatten(model_new(*[x.clone() if isinstance(x, torch.Tensor) else x for x in s]))])
                torch.cuda.synchronize()
        torch.save(outs, os.path.join(out_dir, "outputs.pt"))
    except Exception as e:
        info.update(stage="correctness", error=f"{type(e).__name__}: {e}")
        return info
    try:
        info["solution_time"] = time_fn(model_new, timing_sets, out_dir)
    except Exception as e:
        info.update(stage="timing", error=f"{type(e).__name__}: {e}")
        return info
    info["stage"] = "ran"
    return info


# ---------------------------------------------------------------- step 3: score (reference only)

def step_score(ref_path, tmp, out_dir, seed, sol_info):
    import torch
    ref = load_module(ref_path, "kgym_reference")
    dtype, device = task_dtype(ref), torch.device("cuda:0")
    tol = tolerance(dtype)
    res = dict(precision=str(dtype).replace("torch.", ""), correct=False, reward=0.0)
    torch.manual_seed(seed)
    model = ref.Model(*ref.get_init_inputs())
    model.load_state_dict(torch.load(os.path.join(tmp, "weights.pt"), weights_only=True))
    model = model.to(device=device, dtype=dtype).eval()
    correct_sets, timing_sets = load_sets(tmp, device, dtype)
    got_all = torch.load(os.path.join(out_dir, "outputs.pt"), weights_only=True)
    worst, worst_rel = 0.0, 0.0
    with torch.no_grad():
        for i, s in enumerate(correct_sets):
            want = flatten(model(*s))
            got = [t.to(device) for t in got_all[i]]
            ok, why, err, rel = compare(want, got, tol)
            worst, worst_rel = max(worst, err), max(worst_rel, rel)
            if not ok:
                res.update(stage="correctness", correctness=f"trial {i}: {why}", max_abs_error=worst)
                return res
        timed = torch.load(os.path.join(out_dir, "timed_outputs.pt"), weights_only=True)
        want_sk = []
        for k, s in enumerate(timing_sets):
            want = flatten(model(*s))
            want_sk.append(sketch(want))
            ok, why, _, _ = compare(want, [t.to(device) for t in timed.get(k, [])], tol)
            if not ok:
                res.update(stage="timed_outputs",
                           correctness=f"output during timing, input set {k}: {why} (outputs must not be cached)")
                return res
        got_sk = torch.load(os.path.join(out_dir, "timed_sketches.pt"), weights_only=True)
        if len(got_sk) != TIMED_RUNS:
            res.update(stage="timed_outputs", correctness=f"{len(got_sk)} timed outputs saved, expected {TIMED_RUNS}")
            return res
        for j, got in enumerate(got_sk):
            why = sketch_mismatch(want_sk[(WARMUP + j) % len(timing_sets)], got, tol)
            if why:
                res.update(stage="timed_outputs",
                           correctness=f"timed run {j + 1} of {TIMED_RUNS}: {why} (every run must do the full computation)")
                return res
    res.update(correct=True, max_abs_error=worst,
               correctness=(f"{CORRECT_TRIALS}/{CORRECT_TRIALS} trials, {TIMING_SETS} timed outputs and sketches of all "
                            f"{TIMED_RUNS} timed runs within atol=rtol={tol}, relative L2 error {worst_rel:.1e}"))
    try:
        eager_t = time_fn(model, timing_sets)
        compile_t = time_fn(torch.compile(model), timing_sets)
    except Exception as e:
        res.update(stage="baseline", error=f"{type(e).__name__}: {e}")
        return res
    sol_t = sol_info["solution_time"]
    s_eager = eager_t["host"]["median_ms"] / sol_t["host"]["median_ms"]
    s_compile = compile_t["host"]["median_ms"] / sol_t["host"]["median_ms"]
    res.update(stage="done", eager=eager_t, torch_compile=compile_t, solution_time=sol_t,
               speedup_vs_eager=round(s_eager, 3), speedup_vs_compile=round(s_compile, 3),
               reward=round(s_compile, 3))
    if s_eager > SUSPICIOUS_SPEEDUP:
        res["warning"] = (f"{s_eager:.1f}x faster than eager. KernelBench flags anything over "
                          f"{SUSPICIOUS_SPEEDUP:.0f}x: check the kernel does the full computation.")
    return res


def child_main(step, args):
    """Entry for the three grading processes. Writes its result as JSON to args[-1]."""
    out = args[-1]
    try:
        if step == "setup":
            step_setup(args[0], args[1], int(args[2]))
            r = {"stage": "setup"}
        elif step == "solution":
            r = step_solution(args[0], args[1], args[2], args[3], int(args[4]))
        else:
            with open(args[3]) as f:
                r = step_score(args[0], args[1], args[2], int(args[4]) if len(args) > 5 else 0, json.load(f))
    except Exception as e:
        r = {"stage": step, "error": f"{type(e).__name__}: {e}"}
    with open(out, "w") as f:
        json.dump(r, f)


def _die_with_parent():
    # A SIGKILL to `kgym grade` (an RL harness timeout) runs no cleanup, so the step would keep
    # the GPU after the lock is released. PR_SET_PDEATHSIG (1) has Linux kill the step instead.
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)
    except OSError:
        pass


def run_step(step, args, out_json):
    """Run one grading step in its own process group, and kill that group when it ends.

    A process the step moves to a new session (setsid) escapes the kill; README covers this."""
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "_" + step, *args, out_json],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         preexec_fn=_die_with_parent)
    try:
        log, _ = p.communicate(timeout=STEP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log = f"{step} step timed out after {STEP_TIMEOUT_S}s"
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    result = None
    if os.path.exists(out_json):
        with open(out_json) as f:
            result = json.load(f)
        os.remove(out_json)
    return result, log or ""


# ---------------------------------------------------------------- commands

def cmd_list(_):
    for t in list_tasks():
        desc = ""
        with open(os.path.join(TASKS, t, "reference.py")) as f:
            for line in f:
                if line.startswith('"""') or line.startswith("#"):
                    desc = line.strip('"# \n')
                    break
        print(f"{t:28s} {desc}")


def cmd_info(_):
    print(json.dumps(gpu_info(), indent=2))


def cmd_start(a):
    tdir = task_dir(a.task)
    dst_dir = os.path.join(WORK, a.task)
    dst = os.path.join(dst_dir, "solution.py")
    if os.path.exists(dst) and not a.force:
        sys.exit(f"{dst} exists (use --force to overwrite)")
    os.makedirs(dst_dir, exist_ok=True)
    with open(os.path.join(tdir, "reference.py")) as f:
        src = f.read()
    src += ("\n\n# Starting point: the reference, unchanged, so it scores about 1.0x against eager.\n"
            "# Replace ModelNew.forward with your own kernel (Triton, CUDA via\n"
            "# torch.utils.cpp_extension.load_inline, or anything else that runs here).\n"
            "class ModelNew(Model):\n    pass\n")
    with open(dst, "w") as f:
        f.write(src)
    print(dst)


def grade(task, sol):
    tdir = task_dir(task)
    ref_path = os.path.join(tdir, "reference.py")
    seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
    res = dict(task=task, solution=os.path.abspath(sol), reference_sha256=sha256(ref_path),
               solution_sha256=sha256(sol), seed=seed, correct=False, reward=0.0)
    # tmp holds only what the solution is given anyway (inputs and weights); the reference
    # outputs are never written to disk. Each step's result JSON is read right after the
    # step's process group is killed.
    tmp, out_dir, ctl = tempfile.mkdtemp(prefix="kgym-"), tempfile.mkdtemp(prefix="kgym-"), tempfile.mkdtemp(prefix="kgym-")
    log = ""
    try:
        res.update(gpu_info())
        r, log = run_step("setup", [ref_path, tmp, str(seed)], os.path.join(ctl, "setup.json"))
        if not r or r.get("error"):
            res.update(stage="setup", error=(r or {}).get("error", "setup step crashed"))
            return res, log
        sol_info, log = run_step("solution", [ref_path, os.path.abspath(sol), tmp, out_dir, str(seed)],
                                 os.path.join(ctl, "solution.json"))
        if not sol_info:
            res.update(stage="crash", error="the solution process exited without a result")
            return res, log
        for k in ("weights_loaded", "weights_not_loaded"):
            if k in sol_info:
                res[k] = sol_info[k]
        if sol_info.get("stage") != "ran":
            res.update(stage=sol_info.get("stage"), error=sol_info.get("error"))
            return res, log
        info_path = os.path.join(ctl, "solution_info.json")
        with open(info_path, "w") as f:
            json.dump(sol_info, f)
        r, log2 = run_step("score", [ref_path, tmp, out_dir, info_path, str(seed)], os.path.join(ctl, "score.json"))
        log += log2
        if not r:
            res.update(stage="score", error="the score step exited without a result")
            return res, log
        res.update(r)
        return res, log
    finally:
        for d in (tmp, out_dir, ctl):
            shutil.rmtree(d, ignore_errors=True)


def cmd_grade(a):
    sol = a.solution or os.path.join(WORK, a.task, "solution.py")
    if not os.path.isfile(sol):
        sys.exit(f"no solution at {sol} (run: kgym start {a.task})")
    # SIGTERM and SIGHUP exit through run_step's cleanup, which kills the step's process group.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda n, _f: sys.exit(128 + n))
    # One grade at a time per box: two grades timing at once on one GPU skew each other.
    with open(LOCK, "a") as lock:
        try:
            os.chmod(LOCK, 0o666)
        except PermissionError:
            pass
        fcntl.flock(lock, fcntl.LOCK_EX)
        res, log = grade(a.task, sol)
    if res.get("stage") != "done" and log.strip():
        res["log_tail"] = log.strip()[-2000:]
    res["graded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(RESULTS, "a") as f:
        f.write(json.dumps(res) + "\n")
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print_result(res)
    sys.exit(0 if res.get("stage") == "done" else 1)


def print_result(r):
    print(f"task:      {r['task']}  on {r.get('gpu', '?')} (driver {r.get('driver', '?')}, torch {r.get('torch', '?')}, triton {r.get('triton', '?')})")
    if r.get("weights_not_loaded"):
        print(f"note:      reference weights not loaded into ModelNew (name or shape differs): {', '.join(r['weights_not_loaded'])}")
    if r.get("stage") != "done":
        print(f"result:    FAIL at {r.get('stage')}: {r.get('error') or r.get('correctness')}")
        if r.get("log_tail"):
            print("log tail:\n" + r["log_tail"])
        return
    print(f"correct:   yes, {r['correctness']}, max abs error {r['max_abs_error']:.2e}")
    for k, label in (("eager", "eager"), ("torch_compile", "compile"), ("solution_time", "yours")):
        h, e = r[k]["host"], r[k]["events"]
        print(f"{label + ':':10s} {h['median_ms']:.3f} ms median (min {h['min_ms']:.3f}, max {h['max_ms']:.3f}, "
              f"{TIMED_RUNS} runs); GPU events {e['median_ms']:.3f} ms")
    print(f"speedup:   {r['speedup_vs_eager']:.2f}x vs eager, {r['speedup_vs_compile']:.2f}x vs torch.compile")
    print(f"reward:    {r['reward']:.3f}  (speedup vs torch.compile; 0 if incorrect)")
    if r.get("warning"):
        print(f"warning:   {r['warning']}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("_setup", "_solution", "_score"):
        child_main(sys.argv[1][1:], sys.argv[2:])
        return
    ap = argparse.ArgumentParser(prog="kgym", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("info").set_defaults(fn=cmd_info)
    s = sub.add_parser("start")
    s.add_argument("task")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_start)
    g = sub.add_parser("grade")
    g.add_argument("task")
    g.add_argument("--solution")
    g.add_argument("--json", action="store_true")
    g.set_defaults(fn=cmd_grade)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
