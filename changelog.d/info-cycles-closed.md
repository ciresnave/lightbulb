kind: internal module cycles removed
---
The remaining five module cycles that CodeRipper's MOD-002 reported are gone (ROADMAP G3, G7 to G9): in
`engine`, `multi_gpu`, `api`, `model_fuel`, and between `tls` and the ACME modules. Code moved between
modules without behaviour changes, and every public path is unchanged.
