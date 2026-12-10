kind: **BREAKING**: `execute_contract_with_runner` moved
---
`execute_contract_with_runner` moved from `lightbulb::contracts::executor` to `lightbulb::api::openai::contract_runner`.
Its signature is unchanged. This removes the dependency of `contracts` on `api` (ROADMAP G1).
