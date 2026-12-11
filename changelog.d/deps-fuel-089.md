kind: **BREAKING**: Fuel 0.89.6 and mlmf 0.12.3
---
Fuel 0.87.0 -> 0.89.6 (every `fuel-*` crate this project names) and mlmf 0.11.49 -> 0.12.3. Public items that take or
return Fuel types are now on 0.89.6, which is why this is breaking. No source change was needed.

Verified with the CI test command on Windows, CPU. No GPU run and no real-checkpoint run.
