kind: Byte-level GGUF tokenizers add BOS
---
A GGUF with a byte-level BPE tokenizer (`tokenizer.ggml.model = gpt2`) now follows its `add_bos_token` and `add_eos_token` (ROADMAP B22); only `laguna` did before. When `add_bos_token` is absent, `llama-bpe` (Llama 3) adds BOS, as its `tokenizer.json` does, and the other `pre` values do not. This changes the prompt ids of `/v1/completions` and of chat templates that do not write BOS themselves, on `llama-bpe`, `command-r` and `deepseek` GGUFs. `gguf_bpe_tokenizer_fidelity` now compares ids with special tokens on for `llama-bpe` and `laguna`: the `llama-bpe` pair disagreed on all 134 cases before and on none after.

Also removes an internal working record that did not belong in the repository.
