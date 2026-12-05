kind: **BREAKING**: `force_https` believes `X-Forwarded-Proto` only from loopback or a listed proxy; persistant 0.18
---
In 0.29.4 through 0.31.1, with TLS and `force_https` enabled, a plain-HTTP request was served without the redirect, whoever sent it, in two ways: it carried `X-Forwarded-Proto: https`, or its request line named an absolute `https://` target. Both now count only from loopback or an address in `trusted_proxies` (`LIGHTBULB_TRUSTED_PROXIES`), and a request with more than one `X-Forwarded-Proto` value is redirected. A reverse proxy on another host must be listed.

The redirect goes to the host the request named, on the HTTPS listener's port (it was `https://localhost/<path>` for HTTP/1.1); a request naming no usable host gets 400.

`persistant`, `persistant-sqlx` and `persistant-relational` move from 0.17.1 to 0.18.40 (they require Rust 1.94; the pinned toolchain is 1.98.0). The lockfile also moves `capant` from 0.1.0 to 0.1.16.

0.31.2 was merged but not published. Its changes ship in this release:

A server with an ACME source now checks its certificate every 12 hours and replaces one with 30 days or less left without a restart: the TLS config takes its certificate from a swappable resolver, and the challenge tokens go into the handler the server's own router answers from (a challenge address the server already holds is not an error). An attempt is limited to 10 minutes, a certificate another process wrote to the same directory is picked up at the next check, and the task stops when the server does. A failed renewal is logged at ERROR, retried hourly, and the current certificate stays in service; a start whose renewal fails serves the cached certificate while it is unexpired, where it used to refuse.

A cached certificate chain is read the same way whether or not its base64 is padded.

A cached key that does not belong to the cached certificate is treated as nothing cached, and the cached key file is owner-only on Unix.

Verified by unit tests (a real in-memory TLS handshake before and after a swap; the renewal window; the failure paths; chains with and without padding). Against the local Pebble CA (not a public one) a second certificate was issued while another listener held the challenge port; the 12-hour loop itself has not been run against a CA. Fixed on the way: the challenge responder was aborted without being waited for, so the port could still be held when the server bound it.

Added `GET /v1/lightbulb/admin/model/info` (admin-only): the default model name and, per held model, its kind, whether it can answer now, and which tier resolved its chat template.

`force_https` redirects only requests that arrive over HTTP.

README: quickstart moved ahead of Building and now states the measured peak memory; the TLS section is marked embedder-only and rewritten against the real `TlsConfig` (the earlier snippets named fields that do not exist; the new ones compile); a real `lightbulb-cli pull` example; `/models/` is ignored by git.
