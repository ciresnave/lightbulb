kind: **BREAKING**: direct dependencies moved to their latest major releases
---
Moved to the latest release: base64 0.23, httpant-client 0.9, jsonschema 0.65, kiss-ops-vocab and kiss-ref-core 0.7,
metrics 0.25, metrics-exporter-prometheus 0.19, minijinja and minijinja-contrib 3, parking_lot 0.13, the persistant
crates 0.28, rand 0.10, refinery 0.10, reqwest 0.13 (rustls without a bundled crypto provider; the CLI installs ring),
sha2 0.11, sysinfo 0.40, tokenizers 0.23 and tower-http 0.7.

Visible changes:
- `SharedSystemMetrics` is now `Arc<Mutex<Option<sysinfo::System>>>`: sysinfo 0.40 can fail to read a system. On such
  a machine `/metrics` omits the two memory gauges, and `/v1/lightbulb/admin/metrics` and
  `/v1/lightbulb/admin/scheduler/stats` answer 503 (documented in `docs/openapi.json`).
- Public tokenizer types follow tokenizers 0.23; errors setting a GGUF tokenizer's normalizer or special tokens are now
  returned instead of dropped.
- Chat templates run on minijinja 3 (objects are built with `Value::from_pairs`; whitespace trimming is configured
  through the syntax builder). Rendered prompts are unchanged: the template test suites pass.

Verified with the CI test command on Windows, CPU. No GPU run and no real-checkpoint run.
