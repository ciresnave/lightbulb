kind: **BREAKING**: the `lightbulb_result` response field is removed; CI compiles the `vulkan` feature; a local benchmark history for `decode_step_bench`
---
**BREAKING:** a chat completion no longer carries the top-level `lightbulb_result` field (`ChatCompletionResponse::lightbulb_result`
and the JSON key are gone). A request with `lightbulb.output_contract` still runs its validate-and-retry loop and returns the final
attempt's text in `choices[0]` with `usage` over every attempt, but the response no longer reports `parse_success`, `attempts`,
`latency_ms` or the parsed `output`. Migration: a client that read `lightbulb_result` and needs a guaranteed shape sends the
standard `response_format` (`json_object` or `json_schema`) and parses `choices[0].message.content` itself. No in-repo
consumer read the field outside its own tests (searched `git ls-files`: `chat.rs`, `contracts/`, docs); the contract test now
asserts the key is absent.

No CI job built the `vulkan` feature, so a change that broke it would have passed every check. The Linux job now
compiles the library and tests with `--features vulkan`. It compiles only: hosted runners have no GPU. CUDA is not
covered, because a hosted runner has no CUDA toolkit.

Also records in `ROADMAP.md` (I1) a greedy comparison of Laguna XS 2.1 with llama.cpp on one prompt.

`decode_step_bench` keeps a local benchmark history when `LB_BENCH_HISTORY` names a file: it appends one JSON line per
run and prints the change since the last run of the same model file, device, prompt length and step count.

New, opt-in: `LIGHTBULB_SERVING_PRECISION=bf16` serves a SafeTensors-directory model with bf16 projection matrices and a
bf16 KV pool (about half the bytes of each); the default stays `f32` and every existing golden is unchanged. bf16 runs Fuel's
promoted regime (155 promoting casts per realize on TinyLlama 1.1B per Fuel, different accumulation), so its logits differ.
A `.gguf` ignores it. Verified on a tiny synthetic model on CPU only (its own frozen tokens, alone and batched); no real-model
memory, speed or divergence measurement yet. An unknown value refuses to load.

`persistant`, `persistant-sqlx` and `persistant-relational` move from 0.28.4 to 0.29.6 (no source change was needed; the library and test targets compile and the 1024 library tests pass; the Postgres tests need a database and were not run locally).
