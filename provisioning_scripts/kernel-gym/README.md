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

The shapes at the top of each `reference.py` come from Qwen3-8B's `config.json`. Change them to
match the model you serve, or add a task: make `tasks/<name>/reference.py` in the format above.
Set `PRECISION` in the file for fp16 or bf16; without it the task runs in fp32.

## How grading works

1. **Isolation.** Each grade runs in a fresh process with a 15 minute limit, so a crashing or
   hanging kernel only fails its own grade.
2. **Same weights.** Both models are built from the same seed. If `ModelNew` has the same
   parameter names as `Model`, it is loaded with the reference's weights.
3. **Correctness.** 5 trials, each with new random inputs. The solution gets its own copy of the
   inputs. Every output must match the reference within `allclose` at KernelBench's tolerance
   (1e-2 for fp16 and bf16, 1e-4 for fp32), with a relative L2 error under the same number, and
   no NaN or inf. The L2 check is stricter than KernelBench's: a 4096-wide softmax has values
   near 2.4e-4, so a kernel returning a constant passes `allclose` at 1e-2 and fails the L2 check.
4. **Timing.** Eager reference, `torch.compile` of the reference, and the solution, each with 10
   warmup runs and 100 timed runs. CUDA events, and a 256 MiB write before every run to clear
   the L2 cache, as KernelBench's `timing.py` does. Medians are reported with min and max.
5. **Score.** `reward` is the speedup over `torch.compile`, and 0 when the output is wrong. A
   result over 10x faster than eager gets a warning to check by hand, as in KernelBench.

Every grade is appended to `results.jsonl` with the GPU, driver, versions, timings, and the
SHA-256 of the reference and solution files. `kgym grade --json` prints the same record, and the
exit code is 0 only when the solution is correct, so the grader can serve as a reward function
for an RL environment.

## Reading the numbers

- Differences of a few percent between runs are noise. Grade the same file twice before
  trusting a small win.
- The L2 clear makes reads come from GPU memory, but writes can still sit in the L2 cache when
  the timed run ends. A small memory-bound kernel can then look faster than the card's memory
  bandwidth allows.
- Some KernelBench problems do not fit a 24 GB card: level 1 `19_ReLU` makes a 6 GiB input and
  ran out of memory on an RTX 4090. Shrink the shapes in `get_inputs()` first.
