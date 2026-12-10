kind: docs, fix: more public items documented; `dequantize_tensor` accepts input at any address
---
Doc comments for the public items of the GGUF parser, the model-runner types, adaptive provider selection, checkpoint
metadata, the context cache and connection pool, the `/v1/completions` response types, the quantization formats,
conversation history, query-analysis errors and operators, and the slot pool (ROADMAP G5). A doc comment that sat on a
private helper now sits on `create_checkpoint`, and the quantization module header now says which two formats it
converts.

`quantization::dequantize_tensor` no longer requires its input bytes to be aligned, and an element count too large for
the data is always returned as an error. Both have tests; the alignment test failed before the change.
