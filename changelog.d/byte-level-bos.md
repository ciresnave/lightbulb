kind: **BREAKING**: Fuel 0.93.0; prefix sharing on by default; byte-level GGUF tokenizers add BOS
---
Fuel 0.93.0 (from 0.92.0).

Prefix sharing is now ON by default (#227): `LIGHTBULB_PREFIX_SHARING` unset, `ApiConfig::default()` and `EngineOptions::default()` (so also `ModelRunner::start`) share. `0`/`false`/`off`, or any value other than `1`/`true`/`yes`/`on`, switches the variable off. Hybrid models still never share; prefix retention stays off (`0` blocks).

A GGUF with a byte-level BPE tokenizer (`tokenizer.ggml.model = gpt2`) now follows its `add_bos_token` and `add_eos_token` (ROADMAP B22); only `laguna` did before. When `add_bos_token` is absent, `llama-bpe` (Llama 3) adds BOS, as its `tokenizer.json` does, and the other `pre` values do not. This changes the prompt ids of `/v1/completions` and of chat templates that do not write BOS themselves, on `llama-bpe`, `command-r` and `deepseek` GGUFs. `gguf_bpe_tokenizer_fidelity` now compares ids with special tokens on for `llama-bpe` and `laguna`: the `llama-bpe` pair disagreed on all 134 cases before and on none after.

Also removes an internal working record that did not belong in the repository.
