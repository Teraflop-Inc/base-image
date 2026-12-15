#!/usr/bin/env python3
"""Kernel gym: write a faster GPU kernel for a PyTorch op, and grade it on this GPU.

Task and solution files use the KernelBench format (https://github.com/ScalingIntelligence/KernelBench,
MIT): a task's reference.py defines `class Model(nn.Module)`, `get_inputs()` and `get_init_inputs()`;
a solution defines `class ModelNew(nn.Module)` with the same constructor arguments.

Grading follows KernelBench's eval (src/kernelbench/eval.py and timing.py): correctness over several
random-input trials with allclose at the task's precision, then cold-L2 CUDA-event timing. On top of
that it also times torch.compile of the reference, so a score says whether the kernel beats the
compiler, not only eager PyTorch.

  kgym list                      tasks on this box
  kgym info                      GPU, driver, torch and triton versions
  kgym start <task>              copy the task to work/<task>/solution.py as a starting point
  kgym grade <task> [--solution PATH] [--json]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

GYM = os.environ.get("KGYM_HOME", os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(GYM, "tasks")
WORK = os.path.join(GYM, "work")
RESULTS = os.path.join(GYM, "results.jsonl")

CORRECT_TRIALS = 5
WARMUP = 10
TIMED_RUNS = 100
SUSPICIOUS_SPEEDUP = 10.0  # KernelBench flags kernels this much faster than eager for a manual look
GRADE_TIMEOUT_S = 900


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
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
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


# ---------------------------------------------------------------- grading (runs in a child process)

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


def rel_error(want, got):
    # allclose alone is weak when outputs are small: a 4096-wide softmax has values near 2.4e-4,
    # far under atol=1e-2, so a kernel returning a constant would pass. The relative L2 error
    # catches that.
    w, g = want.float(), got.float()
    return ((w - g).norm() / w.norm().clamp_min(1e-30)).item()


def make_models(ref, sol, seed, device, dtype):
    import torch
    init = ref.get_init_inputs()
    torch.manual_seed(seed)
    model = ref.Model(*init).to(device=device, dtype=dtype).eval()
    torch.manual_seed(seed)
    model_new = sol.ModelNew(*init).to(device=device, dtype=dtype).eval()
    # Same parameter names: start the solution from the reference's weights, so a solution that
    # creates its parameters in a different order is not marked wrong.
    ref_sd, new_sd = model.state_dict(), model_new.state_dict()
    if ref_sd and set(ref_sd) == set(new_sd):
        model_new.load_state_dict(ref_sd)
    return model, model_new


def flatten(out):
    import torch
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in flatten(o)]
    raise TypeError(f"output must be a tensor or a tuple of tensors, got {type(out).__name__}")


def check_correct(ref, model, model_new, device, dtype):
    import torch
    tol = tolerance(dtype)
    torch.manual_seed(42)
    seeds = [int(torch.randint(0, 2**31 - 1, (1,)).item()) for _ in range(CORRECT_TRIALS)]
    worst = 0.0
    worst_rel = 0.0
    with torch.no_grad():
        for i, s in enumerate(seeds):
            torch.manual_seed(s)
            inputs = [to_device(x, device, dtype) for x in ref.get_inputs()]
            # The solution gets its own copy, taken before the reference runs, so neither side can
            # change what the other sees by writing into its inputs.
            new_in = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
            want = flatten(model(*inputs))
            del inputs
            torch.cuda.synchronize()
            got = flatten(model_new(*new_in))
            torch.cuda.synchronize()
            if len(want) != len(got):
                return False, f"trial {i}: {len(got)} outputs, expected {len(want)}", worst
            for w, g in zip(want, got):
                if w.shape != g.shape:
                    return False, f"trial {i}: output shape {tuple(g.shape)}, expected {tuple(w.shape)}", worst
                if not torch.isfinite(g.float()).all():
                    return False, f"trial {i}: output has NaN or inf", worst
                err = (w.float() - g.float()).abs().max().item()
                rel = rel_error(w, g)
                worst, worst_rel = max(worst, err), max(worst_rel, rel)
                if not torch.allclose(w.float(), g.float(), atol=tol, rtol=tol):
                    return False, f"trial {i}: max abs error {err:.3e} (atol=rtol={tol})", worst
                if rel > tol:
                    return False, f"trial {i}: relative L2 error {rel:.3e} > {tol}", worst
            del want, got, new_in
    return True, (f"{CORRECT_TRIALS}/{CORRECT_TRIALS} trials within atol=rtol={tol}, "
                  f"relative L2 error {worst_rel:.1e}"), worst


def time_fn(fn, inputs):
    import torch
    # Cold L2 before every run, like KernelBench's timing.py: write a buffer bigger than any L2.
    flush = torch.empty(256 * 2**20, dtype=torch.int8, device="cuda")
    with torch.no_grad():
        for _ in range(WARMUP):
            fn(*inputs)
        torch.cuda.synchronize()
        times = []
        for _ in range(TIMED_RUNS):
            flush.zero_()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn(*inputs)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    return dict(median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times))


def grade_child(task, solution_path, out_path):
    import torch
    t0 = time.time()
    tdir = task_dir(task)
    ref_path = os.path.join(tdir, "reference.py")
    res = dict(task=task, solution=os.path.abspath(solution_path), reference_sha256=sha256(ref_path),
               solution_sha256=sha256(solution_path), correct=False, reward=0.0)
    try:
        res.update(gpu_info())
        ref = load_module(ref_path, "kgym_reference")
        dtype = getattr(ref, "PRECISION", torch.float32)
        res["precision"] = str(dtype).replace("torch.", "")
        device = torch.device("cuda:0")
        try:
            sol = load_module(solution_path, "kgym_solution")
            model, model_new = make_models(ref, sol, 0, device, dtype)
        except Exception as e:
            res.update(stage="load", error=f"{type(e).__name__}: {e}")
            return res
        try:
            ok, why, err = check_correct(ref, model, model_new, device, dtype)
        except Exception as e:
            res.update(stage="correctness", error=f"{type(e).__name__}: {e}")
            return res
        res.update(correct=ok, correctness=why, max_abs_error=err)
        if not ok:
            res["stage"] = "correctness"
            return res
        torch.manual_seed(0)
        inputs = [to_device(x, device, dtype) for x in ref.get_inputs()]
        compiled = torch.compile(model)
        eager_t = time_fn(model, inputs)
        compile_t = time_fn(compiled, inputs)
        sol_t = time_fn(model_new, inputs)
        s_eager = eager_t["median_ms"] / sol_t["median_ms"]
        s_compile = compile_t["median_ms"] / sol_t["median_ms"]
        res.update(stage="done", eager=eager_t, torch_compile=compile_t, solution_time=sol_t,
                   speedup_vs_eager=round(s_eager, 3), speedup_vs_compile=round(s_compile, 3),
                   reward=round(s_compile, 3))
        if s_eager > SUSPICIOUS_SPEEDUP:
            res["warning"] = (f"{s_eager:.1f}x faster than eager. KernelBench flags anything over "
                              f"{SUSPICIOUS_SPEEDUP:.0f}x: check the kernel does the full computation.")
        return res
    finally:
        res["grade_seconds"] = round(time.time() - t0, 1)
        with open(out_path, "w") as f:
            json.dump(res, f)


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


def cmd_grade(a):
    tdir = task_dir(a.task)
    sol = a.solution or os.path.join(WORK, a.task, "solution.py")
    if not os.path.isfile(sol):
        sys.exit(f"no solution at {sol} (run: kgym start {a.task})")
    out = os.path.join(os.path.dirname(os.path.abspath(sol)), ".kgym-result.json")
    if os.path.exists(out):
        os.remove(out)
    # Grade in a child process: a kernel that crashes or hangs the CUDA context cannot take the
    # grader with it, and every grade starts from a clean Triton/torch.compile state.
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "_grade", a.task, sol, out],
                           capture_output=True, text=True, timeout=GRADE_TIMEOUT_S)
        log = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        p, log = None, f"timed out after {GRADE_TIMEOUT_S}s"
    if os.path.exists(out):
        with open(out) as f:
            res = json.load(f)
    else:
        res = dict(task=a.task, solution=os.path.abspath(sol), correct=False, reward=0.0, stage="crash",
                   error=f"grader exited with code {p.returncode if p else 'timeout'}")
    if not res.get("correct") and log.strip():
        res["log_tail"] = log.strip()[-2000:]
    res["graded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(RESULTS, "a") as f:
        f.write(json.dumps(res) + "\n")
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print_result(res)
    sys.exit(0 if res.get("correct") else 1)


def print_result(r):
    print(f"task:      {r['task']}  on {r.get('gpu', '?')} (driver {r.get('driver', '?')}, torch {r.get('torch', '?')}, triton {r.get('triton', '?')})")
    if not r.get("correct"):
        print(f"result:    FAIL at {r.get('stage')}: {r.get('error') or r.get('correctness')}")
        if r.get("log_tail"):
            print("log tail:\n" + r["log_tail"])
        return
    print(f"correct:   yes, {r['correctness']}, max abs error {r['max_abs_error']:.2e}")
    for k, label in (("eager", "eager"), ("torch_compile", "compile"), ("solution_time", "yours")):
        t = r[k]
        print(f"{label + ':':10s} {t['median_ms']:.3f} ms median (min {t['min_ms']:.3f}, max {t['max_ms']:.3f}, {TIMED_RUNS} runs)")
    print(f"speedup:   {r['speedup_vs_eager']:.2f}x vs eager, {r['speedup_vs_compile']:.2f}x vs torch.compile")
    print(f"reward:    {r['reward']:.3f}  (speedup vs torch.compile; 0 if incorrect)")
    if r.get("warning"):
        print(f"warning:   {r['warning']}")


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "_grade":
        grade_child(*sys.argv[2:5])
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
