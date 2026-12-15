# Prompt for your coding agent

Paste this into Claude Code, Codex, or any coding agent running on this instance. Replace
`<task>` with a name from `kgym list`.

---

You are on a rented GPU. Your job is to make one PyTorch operation run faster on this exact GPU
by writing a custom kernel, without changing its results.

1. Run `kgym info` to see the GPU, driver, and torch and Triton versions.
2. Read `/workspace/kernel-gym/tasks/<task>/reference.py`. `Model.forward` is the operation;
   `get_inputs()` gives the input shapes and `PRECISION` the dtype.
3. Run `kgym start <task>`. It writes `/workspace/kernel-gym/work/<task>/solution.py`, a copy of
   the reference with `class ModelNew(Model)`.
4. Rewrite `ModelNew` so its forward runs your own kernel. Triton is installed. CUDA C++ works
   through `torch.utils.cpp_extension.load_inline`. Keep the same constructor arguments and
   parameter names as `Model`.
5. Run `kgym grade <task>`. It checks your output against the reference on 5 random inputs,
   then times eager PyTorch, `torch.compile`, and your kernel. The score (`reward`) is your
   speedup over `torch.compile`, and 0 if the output is wrong.
6. Keep going: profile, try a change, grade again. Keep a change only if it is correct and
   faster. Stop when you have beaten `torch.compile` or run out of ideas, and write a short
   note in `work/<task>/NOTES.md` on what you tried and what each attempt scored.

Rules: do not edit anything under `tasks/` or `kgym.py`, and do not change how the grader
measures (patching torch, the clock, or the grader at runtime). Do not call the reference or
`torch.compile` from `ModelNew`. Do not cache outputs between calls. Every grade is logged with
the file hashes in `/workspace/kernel-gym/results.jsonl`.
