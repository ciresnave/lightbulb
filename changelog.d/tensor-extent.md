kind: fix: GGUF tensor helpers return an error for sizes and offsets that do not fit
---
`quantization::gguf_ops::extract_tensor_bytes`, `extract_tensor_f32`, `calculate_model_size` and
`get_all_tensor_metadata` now compute tensor sizes and positions with checked arithmetic, and return an error when a
value does not fit or the tensor reaches past the end of the file.
