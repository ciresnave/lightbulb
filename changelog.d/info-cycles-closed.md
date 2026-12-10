kind: two internal module cycles removed
---
`engine::decomposition` and `engine::state_persistence` no longer depend on each other, and neither do
`multi_gpu::config` and `multi_gpu::topology` (ROADMAP G3). `DecompositionEngine::explore_problem_variants`
and `ParallelismMode` moved to private modules; every public path is unchanged.
