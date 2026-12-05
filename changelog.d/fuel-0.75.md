kind: **BREAKING**: Fuel 0.67.0 to 0.75.0
---
- **Dependencies:** every `fuel*` requirement moves from 0.67.0 to 0.75.0. Breaking for library consumers because
  Fuel types appear in this crate's public API. The lock also takes baracuda `0.1.0-alpha.250`. No source change was
  needed. `cargo check --all-targets` passed with default features, with `fuel-cuda` and with `vulkan`; those two are
  compile checks, with no CUDA or Vulkan run.
