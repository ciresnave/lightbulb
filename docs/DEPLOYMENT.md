<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Deploying the server

For a server other machines can reach. To try a model on one machine with no database, use the quickstart in `README.md`.
Written from the source (2026-12-13); no deployment was run from this page. Every variable is in `CONFIGURATION.md`, and
failures are in `TROUBLESHOOTING.md`.

## What you need

- A release build: `cargo build --release`, with `--features fuel-cuda` for CUDA or `--features vulkan` for Vulkan. The
  toolchain is pinned in `rust-toolchain.toml`.
- PostgreSQL 13 or later. Without `DATABASE_URL` the server refuses to start, unless it is given `--no-auth` on a loopback
  address: no database means no authentication, rate limiting or audit log.
- A models directory (`LIGHTBULB_MODELS_DIR`) and the name of one entry in it (`LIGHTBULB_DEFAULT_MODEL`).
- A reverse proxy that terminates TLS. **The `lightbulb` binary serves plain HTTP only**: no variable or flag turns TLS on.
  The TLS types in the library are for programs that embed it.

## First start

1. Create an empty database and set `DATABASE_URL`. The server creates and migrates its tables at startup.
2. Insert the first admin key by hand, as in step 4 of `QUICKSTART.md`. Only the SHA-256 of a key is stored.
3. Start the server, listening where only the proxy can reach it:

   ```bash
   DATABASE_URL=postgresql://lightbulb:...@db/lightbulb \
   LIGHTBULB_BIND_ADDRESS=127.0.0.1:8080 \
   LIGHTBULB_MODELS_DIR=/srv/models LIGHTBULB_DEFAULT_MODEL=model.gguf \
   LIGHTBULB_LOG_FORMAT=json \
   ./target/release/lightbulb
   ```

4. Make further keys with `POST /v1/lightbulb/admin/api-keys`; revoke one with
   `DELETE /v1/lightbulb/admin/api-keys/{id}`.

The default listen address is `0.0.0.0:8080`, every interface.

## Behind the proxy

- Set `LIGHTBULB_TRUSTED_PROXIES` to the IP address of every proxy a request passes through, and have the outermost one set
  `X-Forwarded-For` to the client's address, replacing what the client sent. Without the list, every client counts as the
  proxy's one address, so they share the limits of 300 authentication attempts and 10 failures a minute.
- Turn response buffering off for `/v1/chat/completions` and `/v1/completions`, or streamed replies arrive all at once.
- Give the proxy a read timeout of at least `LIGHTBULB_REQUEST_TIMEOUT_MS` (300 s by default). CPU generation is slow.
- A request body over `LIGHTBULB_MAX_REQUEST_BODY_BYTES` (2 MiB) gets a 413; raise the proxy's limit with it.
- Set `LIGHTBULB_CORS_ORIGINS` if browsers call the server: unset allows any origin.

## Health, metrics and logs

| Path | Auth | Meaning |
|---|---|---|
| `GET /health` | none | `OK` while the process serves HTTP. |
| `GET /health/ready` | none | 200, or 503 when the database does not answer or the configured model is not loaded. |
| `GET /metrics` | none | Prometheus text. Do not forward it from the proxy to the outside. |

Route traffic on `/health/ready`. Logs go to standard output; `RUST_LOG` overrides the default filter
`info,lightbulb=debug`. `LIGHTBULB_AUDIT_RETENTION_DAYS` bounds the audit table, which otherwise keeps every row.

## Stopping and upgrading

The server does not drain on shutdown: stopping the process drops the requests it is serving. Take it out of the proxy
first and let requests finish. To upgrade, stop it, replace the binary and start it; migrations run then. Back up the
database first: there are no down migrations.

## Memory

The server checks a model against the device before loading it, and on a GPU refuses one that does not fit
(`LIGHTBULB_ALLOW_OVERSIZE_MODEL` overrides). The CPU only warns. Measured peaks can exceed that estimate: see the
quickstart in `README.md` for one.
