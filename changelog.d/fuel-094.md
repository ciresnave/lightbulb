kind: **BREAKING**: Fuel 0.94.2; mlmf 0.12.5
---
The Fuel crates move from 0.93.0 to 0.94.2 (`fuel::Device` is part of the public API) and the mlmf crates from
0.12.3 to 0.12.5. No source change was needed.

The real Laguna XS 2.1 Q4_K_M GGUF completes on the CPU with Fuel 0.94.1 (peak working set 22.2 GB on a 64 GB machine). With
Fuel 0.93.0 it loaded but no completion was obtained.
