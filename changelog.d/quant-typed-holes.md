kind: fix: quantize_tensor/dequantize_tensor on Q4K is a typed error, not a panic
---
`dequantize_tensor` and `quantize_tensor` called `ggml-quants` 0.1.0 `Q4K`, whose `quantize`/`dequantize` are `todo!()`, so any Q4_K input panicked; both arms now return an error naming Q4K and the reason, and the module doc example no longer uses it. Tests pin every unsupported dtype (12) in both directions with Q4_0/Q8_0 as the positive control. ROADMAP re-measures the "four unopenable GGUFs" (now one: GGUF v1) and the dtype holes. Library API only: nothing in serving calls these functions.
