kind: **BREAKING**: a non-empty `logit_bias` is a 400; an upgrade guide
---
`/v1/chat/completions` and `/v1/completions` refuse a `logit_bias` with any entry. It was silently ignored, so the
output was not biased and nothing said so. `null` and `{}` are still accepted. For library users, `ExtraSampling`
has a new public field, `has_logit_bias`.

`docs/MIGRATION.md`: what to change when upgrading, for the breaking releases since 0.29.0 that ask something of an
operator or a library user (ROADMAP D2), written from this file; no upgrade was run from it.

Two comments corrected: `check_admission` does count live sessions, and the memory preflight says why it counts
Laguna's mapped expert weights in full.
