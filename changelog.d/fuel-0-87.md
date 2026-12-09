kind: **BREAKING**: Fuel 0.87.0
---
Take Fuel 0.87.0 (from 0.75.0). Breaking because Fuel types are part of lightbulb's public API and a pre-1.0 minor
bump of Fuel is incompatible with 0.75. No lightbulb source change was needed: all targets compile unchanged.

ROADMAP gains section I, rows I1-I4, for serving Poolside Laguna XS 2.1 and S 2.1 (load path, `{% generation %}`,
`enable_thinking`, `poolside_v1` parsers). Rows only; nothing is implemented.

Also takes serde_json 1.0.157 (from 1.0.151) in `Cargo.lock`, and regenerates `docs/THIRD_PARTY_LICENSES.tsv`.
