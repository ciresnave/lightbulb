kind: test and docs only
---
The admin scheduler-stats test no longer fails when other processes move system memory by more than 10% between its
two readings: it samples memory on both sides of the request and retries a reading that falls outside that bracket.

Every public item in `src/api/admin.rs`, `src/api/openai/chat.rs`, `src/api/openai/embeddings.rs`,
`src/engine/mod.rs` and `src/engine/production_providers.rs` now has a doc comment (ROADMAP G5): `-W missing-docs`
on the library goes from 666 warnings to 472. The `production_providers` docs also no longer claim real embeddings or
web search: its vectors are hash-derived placeholders, its search results are mock data, and its file watcher only
reports changes the caller records.
