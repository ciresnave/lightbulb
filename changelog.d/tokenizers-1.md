kind: **BREAKING**: `tokenizers` 1.0
---
`tokenizers` moves from 0.23 to 1.0.1 (features: the defaults plus `regex`), and the `onig` C library leaves the build. The `Tokenizer` returned by `gguf::Content::extract_tokenizer` and held by the loaded-model types is now the 1.x type.

- GGUF tokenizers are built by writing the `tokenizer.json` they describe and loading it, because 1.x has no public way to assemble one in place.
- `tokenizer_ext::TokenizerExt` carries the two calls lightbulb makes everywhere: `ids` and `text`.
- `Split` and `Replace` patterns now run on `fancy-regex`.
- Fuel 0.101.1 still depends on `tokenizers` 0.23, so both versions are in the build. lightbulb passes no tokenizer into Fuel.
- `icu_*` resolves to 2.3, not 2.4: `tk-encode` 0.1.1 requires `~2.3`.
- `deny.toml` now allows BSL-1.0 (Boost, permissive) for `xxhash-rust`, which tokenizers 1.x pulls in.
