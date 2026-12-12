kind: **BREAKING**: GGUF version 1 files are no longer read; headers are read by `mlmf-gguf` (ROADMAP B13)
---
`src/gguf/parser.rs` is now a thin layer over the `mlmf-gguf` crate (`mlmf-core` and `mlmf-ggml` become direct dependencies). This follows the 2026-11-10 ruling that GGUF version 1 is not supported.

- **Version 1 is refused** with "GGUF version 1 is not supported; versions 2 and 3 are", even when Fuel's reader could open the file. The derived-merges allowlist entry whose only verified file was a version 1 file is removed.
- A repeated metadata key now keeps its **first** value (it kept the last), in both `metadata()` and `lightning_metadata()`.
- The tensor directory alone is refused, with metadata still available, when it cannot be read, when a tensor's ggml type is unknown or its shape does not fit the type, or when `general.alignment` is declared but is not a `uint32` power of two. An unknown type used to be listed with its raw code. A repeated tensor name now lists the first record only.
- A file declaring more than 65,536 metadata keys is not read by this parser.
- Metadata arrays may nest 64 deep (was 8), and any non-zero byte reads as a true boolean (values above 1 were refused).

Verified with tests built on synthetic files (`src/gguf/parser.rs`).
