# Upgrading

What to change when moving from an older 0.x release. There is no 1.0 yet. Before 1.0 a breaking change raises the second
number (0.44 to 0.45), so read every **BREAKING** entry in [`CHANGELOG.md`](../CHANGELOG.md) between your version and the new
one. This page collects the ones since 0.29.0 that ask something of you. It was written from the CHANGELOG; no upgrade was run
from it.

## If you run the server

| Changed in | What changes | What to do |
| --- | --- | --- |
| after 0.45.0 | A `logit_bias` with any entry is a 400. It was ignored before. | Stop sending it. |
| 0.44.0 | With `LIGHTBULB_TRUSTED_PROXIES` set, the per-address limiters use the right-most `X-Forwarded-For` entry that is not a listed proxy. | Behind a chain of proxies, list every one of them. |
| 0.42.0 | Prefix sharing is on by default. | To keep it off, set `LIGHTBULB_PREFIX_SHARING=0`. |
| 0.42.0 | Some byte-level BPE GGUF tokenizers (`llama-bpe`, `command-r`, `deepseek`) now produce different prompt ids, following the file's BOS and EOS flags. | Re-record any saved token ids or exact outputs. |
| 0.40.0 | GGUF version 1 files are refused. A repeated metadata key keeps its first value. | Re-convert version 1 files to version 2 or 3. |
| 0.39.0 | On a machine where system information cannot be read, `/metrics` omits the two memory gauges and two admin routes answer 503. | Make monitoring tolerate that. |
| 0.37.0 | `/v1/completions` honours `best_of` (1 to 8, otherwise a 400). It was ignored before. | Stop sending other values. |
| 0.32.0 | `force_https` believes `X-Forwarded-Proto` only from loopback or a listed proxy. | List a reverse proxy on another host in `LIGHTBULB_TRUSTED_PROXIES`. |
| 0.31.0 | `llama` GGUF attention rows load in Hugging Face order, so such files load different weights than before. | Re-check saved outputs. |

The settings named here are described in [`CONFIGURATION.md`](CONFIGURATION.md).

## If you use the library

Fuel types are part of the public API, so a release that moves Fuel is breaking even when no lightbulb source changed
(0.31.0, 0.33.0, 0.34.0, 0.38.0, 0.41.0, 0.42.0, 0.43.0, 0.45.0). Depend on the same Fuel minor version that lightbulb does.

| Changed in | What changes | What to do |
| --- | --- | --- |
| after 0.45.0 | `ExtraSampling` has a new field, `has_logit_bias`. | Add it where you build the struct field by field. |
| 0.45.0 | `ConnectionPool::get` no longer returns "Connection pool exhausted". | Do not rely on that error to limit connections; `max_size` limits idle ones only. |
| 0.39.0 | Direct dependencies moved to new major releases (among them tokenizers 0.23 and sysinfo 0.40). `SharedSystemMetrics` is `Arc<Mutex<Option<sysinfo::System>>>`. | Update code that names those types. |
| 0.37.0 | `CompletionRequest` has a new field, `best_of`. | Add it where you build the struct field by field. |
| 0.36.0 | `execute_contract_with_runner` is in `lightbulb::api::openai::contract_runner`; `ModelRunner` is in `lightbulb::model_fuel::model_runner`. | Change the imports. |
| 0.30.0 | `CertificateSource::Acme` has a new field, `challenge_bind_address`. | Add it to struct literals. |
| 0.29.0 | `CertificateSource::Acme` has a new field, `allow_self_signed_fallback`. With nothing cached and no certificate issued, the server refuses to start instead of serving a self-signed certificate. | Add the field; set it only if you want the self-signed fallback. |
