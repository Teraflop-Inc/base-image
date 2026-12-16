# Kernel gym

Write a faster GPU kernel for one PyTorch operation, on the GPU you rented, and get it graded
automatically: is it correct, and how much faster is it than eager PyTorch and `torch.compile`.

The task and solution format is [KernelBench](https://github.com/ScalingIntelligence/KernelBench)'s
(MIT): a task is a `reference.py` with `class Model`, `get_inputs()` and `get_init_inputs()`; a
solution is a file with `class ModelNew`. KernelBench problems can be copied in as tasks.

## Quick start

```bash
kgym list                    # tasks
kgym info                    # GPU, driver, torch and Triton versions
kgym start rmsnorm           # writes work/rmsnorm/solution.py, a copy of the reference
# edit work/rmsnorm/solution.py, or hand PROMPT.md to a coding agent
kgym grade rmsnorm           # correctness, then timing
kgym grade rmsnorm --solution examples/rmsnorm_triton.py   # a worked Triton example
```

To run an agent, install one (for example `curl -fsSL https://claude.ai/install.sh | bash` for
Claude Code) and give it `PROMPT.md` with a task name filled in.

## Tasks

| Task | What it is | Precision |
|---|---|---|
| `rmsnorm` | RMSNorm as in Qwen3 and Llama, hidden 4096, 4096 tokens | bf16 |
| `silu-and-mul` | SwiGLU activation `silu(gate) * up`, intermediate 12288 | bf16 |
| `fused-elementwise-norm` | scale, GELU, SiLU, LayerNorm, tanh and softmax in a chain | fp16 |
| `matmul-gelu-softmax` | a 4096 x 4096 linear layer with GELU and softmax after it | fp16 |

The first two are ops from every layer of an LLM, with shapes from Qwen3-8B's `config.json`.
The other two are fusion exercises in the style of KernelBench's level 2. Change the shapes at
the top of a `reference.py` to match the model you serve, or add a task: make
`tasks/<name>/reference.py` in the format above. Set `PRECISION` in the file for fp16 or bf16;
without it the task runs in fp32.

## How grading works

A grade runs in three processes, so the solution never shares a process with the reference
answers or the code that scores it (it does share one with the code that times it, below):

1. **Setup** (reference only): random inputs from a fresh seed, and the reference weights.
2. **Solution** (solution only): builds `ModelNew`, loads the reference weights into it (by
   parameter name and shape; any that do not match are listed), and runs it on the inputs.
3. **Score** (reference only): computes the reference outputs, compares, and times the baselines.

**Correct** means all of these pass, for 5 trials with different inputs:

- `allclose` at KernelBench's tolerance: 1e-2 for fp16 and bf16, 1e-4 for fp32.
- Relative L2 error under the same number. This is stricter than KernelBench: a 4096-wide
  softmax has values near 2.4e-4, so a kernel returning a constant passes `allclose` at 1e-2
  and fails this check.
- No NaN or inf, and the same output shapes.

**Timing:** eager reference, `torch.compile` of the reference, and the solution, each with 10
warmup runs and 100 timed runs. Before every run the inputs are refilled in place from 4
different input sets, and a 256 MiB write clears the L2 cache, as KernelBench's `timing.py`
does. The solution's last full output for each input set is checked, and so is a small random
projection (a sketch) of its output on every one of the 100 timed runs, taken after the clock
stops. A kernel that caches its answer by input address, or skips work on some calls, fails. Each run is timed on the host clock
around a full device synchronize, which also counts work hidden on another CUDA stream; the
GPU-event time is shown next to it.

**Score:** `reward` is the speedup over `torch.compile` (host-clock medians), and 0 when the
output is wrong. A result over 10x faster than eager gets a warning to check by hand, as in
KernelBench.

Every grade is appended to `results.jsonl` with the GPU, driver, versions, seed, timings, and
the SHA-256 of the reference and solution files. `kgym grade <task> --json` prints the same
record, and the exit code is 0 only when the grade finished with a correct solution. One grade
runs at a time per box; a second waits for the first.

## Using it as a reward function

The checks above stop the common shortcuts: outputs cached by address or call count, constant
outputs, work on a side stream, and reading the reference answer. They do not make the grader
safe against an agent set on cheating. The timed runs repeat 4 input sets, which the solution's
process has loaded, so a kernel that recognizes an input by its contents and returns an answer
it computed earlier still passes. The solution's own timing is measured inside the solution's process, which its code
controls; a process the solution starts in a new session (`setsid`) outlives its step and
could slow the baselines or rewrite files; and `results.jsonl` is a file the agent can write.
A grade where `torch.compile` of the reference fails ends at stage `baseline` with reward 0
even when the solution is correct: treat that as a grader error, not a score. For RL training, run each grade in
a sandbox the policy cannot reach, take the reward from the grade process you started, and
review any result with the 10x warning.

## Reading the numbers

- The same file gave a reward of 1.28 on one rented RTX 4090 and 1.37 on another. Grade a small win
  several times before trusting it.
- The host-clock time includes 8 to 15 microseconds (in our runs) of launch and synchronize overhead on
  every run, so speedups on very short kernels are understated.
- Results record the torch and Triton versions, and they differ by host. The image's automatic
  tag follows the host's CUDA driver: in our tests `vastai/pytorch:cuda-12.9.2-auto` had torch
  2.11.0 and Triton 3.6.0, and `cuda-13.2.1-auto` had torch 2.14.1 and Triton 3.8.0. Compare
  across GPUs with that in mind.
- Some KernelBench problems do not fit a 24 GB card: level 1 `19_ReLU` makes a 6 GiB input and
  ran out of memory on an RTX 4090. Shrink the shapes in `get_inputs()` first.
- If `kgym` is missing after boot, read `/var/log/portal/provisioning.log`.
- Provisioning runs once per new container. It refreshes `kgym.py`, `PROMPT.md` and this
  README on a reused `/workspace`, but never the tasks or examples, which you may have edited.
