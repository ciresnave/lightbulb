kind: **BREAKING**: a non-empty `logit_bias` is a 400; tool history reaches the model; an upgrade guide
---
`/v1/chat/completions` and `/v1/completions` refuse a `logit_bias` with any entry. It was silently ignored, so the
output was not biased and nothing said so. `null` and `{}` are still accepted. For library users, `ExtraSampling`
has a new public field, `has_logit_bias`.

Multi-turn tool use on `/v1/chat/completions`: an assistant message with `tool_calls` may now carry `content: null`
or no `content` (both were refused), and earlier `tool_calls` and tool results reach the model's chat template when
the follow-up request offers no tools or sets `tool_choice: "none"` (only `role` and `content` did). Requests with `lightbulb.output_contract` keep them
too, on every attempt.

`docs/MIGRATION.md`: what to change when upgrading, for the breaking releases since 0.29.0 that ask something of an
operator or a library user (ROADMAP D2), written from this file; no upgrade was run from it.

Two comments corrected: `check_admission` does count live sessions, and the memory preflight says why it counts
Laguna's mapped expert weights in full.

Fuel 0.95.2 (from 0.95.0), which adds a CUDA kernel binding for Laguna's stacked experts; no model was run on CUDA. Laguna S 2.1 (Q4_K_M) was run on the CPU: it generates, at about 5 seconds a token on a 63 GiB machine.

Tests: batched and alone output are now compared on a real GGUF (`LIGHTBULB_GGUF`), also as a self-hosted workflow step.
