kind: **BREAKING**: `execute_contract_with_runner` and `ModelRunner` moved
---
`execute_contract_with_runner` moved from `lightbulb::contracts::executor` to `lightbulb::api::openai::contract_runner`.
Its signature is unchanged. This removes the dependency of `contracts` on `api` (ROADMAP G1).

`ModelRunner` moved from `lightbulb::engine` (and `lightbulb::engine::model_runner`) to `lightbulb::model_fuel::model_runner`.
Its methods are unchanged, and the job, option and error types stay in `engine::model_runner`. This removes the dependency of `engine` on `model_fuel` (ROADMAP G2).
