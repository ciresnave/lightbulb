kind: docs: A8 ACME design note (HTTP-01 first, redirect exemption, swappable certificate, test plan)
---
Adds docs/A8-ACME-DESIGN.md and points the ROADMAP A8 row at it. States what exists at e477df2 (instant-acme 0.8.5 already a dependency, AcmeChallengeHandler unused, one-shot ServerConfig, no redirect exemption, default HTTP port 8080), the decisions proposed, a test plan with no real CA in CI, and what is not measured: nothing was run against any CA. Docs only.
