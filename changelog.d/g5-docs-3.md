kind: **BREAKING**: `CompletionRequest` gains `best_of`; more public items documented; `dequantize_tensor` accepts input at any address
---
Doc comments for the public items of the GGUF parser, the model-runner types, adaptive provider selection, checkpoint
metadata, the context cache and connection pool, the `/v1/completions` response types, the quantization formats,
conversation history, query-analysis errors and operators, and the slot pool (ROADMAP G5). A doc comment that sat on a
private helper now sits on `create_checkpoint`, and the quantization module header now says which two formats it
converts.

The remaining undocumented public items in the library are documented too, including decomposition, context
compression, GPU interconnect topology, device selection, model loading and download, the `/api/embed` and `/v1/models`
types, and prefix-cache statistics. The library now warns on a public item without documentation, and the clippy
gate rejects the warning.

`quantization::dequantize_tensor` no longer requires its input bytes to be aligned, and an element count too large for
the data is always returned as an error. Both have tests; the alignment test failed before the change.

`ModelMemoryProfile::total_bytes_per_request` is deprecated: it returns the same value as
`kv_cache_bytes_per_request` (ROADMAP G6).

`/v1/completions` honours `best_of` (`1..=8`, otherwise a 400; it was silently ignored): that many candidates are
generated one after another and the one with the highest mean token log-probability is returned.
`usage.completion_tokens` counts all of them. Breaking only for code that builds the public `CompletionRequest`
struct field by field (ROADMAP A5). Tested against a stub runner, not a real model.

Test-only: output contracts now run in CI through a real model runner on a synthetic checkpoint, as does a check that a longer prefill predicts what the decode steps predicted (ROADMAP C1); ragged-length batches are checked
against solo runs (ROADMAP C2).

`serde` is updated to 1.0.230; 1.0.229 was yanked.
