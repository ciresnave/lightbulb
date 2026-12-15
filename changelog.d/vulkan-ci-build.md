kind: CI compiles the `vulkan` feature; a local benchmark history for `decode_step_bench`
---
No CI job built the `vulkan` feature, so a change that broke it would have passed every check. The Linux job now
compiles the library and tests with `--features vulkan`. It compiles only: hosted runners have no GPU. CUDA is not
covered, because a hosted runner has no CUDA toolkit.

Also records in `ROADMAP.md` (I1) a greedy comparison of Laguna XS 2.1 with llama.cpp on one prompt.

`decode_step_bench` keeps a local benchmark history when `LB_BENCH_HISTORY` names a file: it appends one JSON line per
run and prints the change since the last run of the same model file, device, prompt length and step count.
