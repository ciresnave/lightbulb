kind: CI: the `vulkan` feature is compiled on every PR
---
No CI job built the `vulkan` feature, so a change that broke it would have passed every check. The Linux job now
compiles the library and tests with `--features vulkan`. It compiles only: hosted runners have no GPU. CUDA is not
covered, because a hosted runner has no CUDA toolkit.

Also records in `ROADMAP.md` (I1) a greedy comparison of Laguna XS 2.1 with llama.cpp on one prompt.
