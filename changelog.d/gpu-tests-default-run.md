kind: Tests, docs
---
The GPU tests pass in the default run: `nomic_gpu` serialises on a process-wide card lock, its memory-delta test moves to its own binary (`tests/nomic_gpu_served.rs`, helpers in `tests/nomic_support/mod.rs`), and `gpu_paged_vs_contiguous_per_token` loses `#[ignore]` and names its own arm (PlanOnce, capture off, both arms, one sequence) unless `LB_PLAN` is set. New `CLAUDE.md` carries the nvcc `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` rule (board 682 D). ROADMAP: the C2 FlashAttention blocker is retracted (Fuel registers a CUDA decode arm, f16/bf16, `seq_q == 1`, read at Fuel 7c9d7d758, not run) and D5 is split into D5a-D5d. No `src/` change.

Verified on an RTX 4070 laptop with the nvcc define set locally: CUDA 13.3, `nomic_gpu` 5/5 twice, `nomic_gpu_served` 2/2 twice, the paged test passes; CUDA 13.5.79 with cuDNN 9.29 (cold build, new worktree path), all three pass. These tests are `fuel-cuda`-gated and do not run on GitHub.

— lane: lightbulb
