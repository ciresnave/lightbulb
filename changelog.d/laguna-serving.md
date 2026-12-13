kind: GGUF `laguna` (Poolside Laguna) is served
---
- A GGUF declaring `general.architecture = "laguna"` now loads and serves through the paged decoder that Fuel
  0.93.0 provides for it (ROADMAP I1), instead of being refused by name. Both end-of-turn ids stop generation.
- The memory preflight counts Laguna's quantized matrices as Fuel keeps them, and its KV cache from
  `head_count_kv` and `key_length`.
- Verified on a synthetic checkpoint (F32 and Q4_K) through the HTTP API
  (`tests/gguf_synthetic_serving.rs`). The real XS 2.1 file loads; no completion has been obtained from it yet.
