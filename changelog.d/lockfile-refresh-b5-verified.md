kind: Cargo.lock refresh, sharded GGUF checked end to end, blocker text re-checked against Fuel 0.95.2
---
**Dependencies.** `Cargo.lock` refreshed within the existing requirements (58 crates, none a requirement change); `docs/THIRD_PARTY_LICENSES.tsv` regenerated with CI's command (677 to 673 rows). `cargo test --locked --lib`: 1024 passed, 7 ignored.

**Error text.** The `UnsupportedDtype` message no longer cites fuel#489 as the blocker (Fuel 0.95.2 has the BF16-weight matmul): it says BF16 weights are served with `LIGHTBULB_SERVING_PRECISION=bf16` (SafeTensors directories), that a per-request `dtype` is not wired, and that F16 weights and BF16/F16 activations are not supported. The accepted values are unchanged.

**Checked, no code change.** A two-shard GGUF (SmolLM2-135M Q8_0, split with the new `scripts/split_gguf.py`) loads and returns the same greedy text as the unsplit file (CPU, 16 tokens, one prompt). A second Laguna XS 2.1 prompt against llama.cpp b13302 agrees for the first lines, then splits (unexplained, no log-probabilities taken). ROADMAP B1, B2, B5, B11, C5 and I1 rows updated; B2 is blocked on Fuel (`PagedDecodeModel` exists only for the Llama, Llama3, Qwen3 and Laguna types).
