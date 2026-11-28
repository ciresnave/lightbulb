# A8: ACME certificate acquisition: design note

Status: DESIGN, no code. Opened 2026-11-28 (lane: lightbulb), after #358 made the silent self-signed fallback opt-in
(`CertificateSource::Acme.allow_self_signed_fallback`, default false). ACME itself is still unimplemented: with nothing cached the
server refuses to start. This note decides what the implementation has to do; it does not issue a certificate and nothing here was run
against a real CA.

## 1. Facts at `e477df2` (read from the tree; controls stated)

- `get_acme_certificate` (`src/tls.rs`) serves a cached `acme_cert.pem`/`acme_key.pem` from `cert_dir` if it is valid, else refuses
  (or, opted in, generates a self-signed one). It never contacts a CA. Its `directory_url`, `contact_email` and `cache_dir` parameters are unused.
- `AcmeChallengeHandler` (`tls.rs`, a token to key-authorization map) exists and is UNUSED: `grep` for it and for `acme-challenge` in
  `src/` outside `tls.rs` finds nothing (control: the same search for `CertificateManager` finds `api/server.rs`).
- `instant-acme` 0.8.5 is already a dependency (`Cargo.toml:124`, `default-features = false, features = ["ring"]`; `Cargo.lock`), as are
  `rcgen` 0.14, `rustls` 0.23, `tokio-rustls` 0.26. Nothing calls it.
- The server builds ONE `rustls::ServerConfig` at startup from the PEM bytes (`api/server.rs`, `serve`): a certificate change needs a restart.
- `is_certificate_valid` treats a certificate with 30 days or less left as INVALID (`tls.rs`), so a cached cert inside that window is not served.
- Default HTTP bind is `0.0.0.0:8080` (`api/mod.rs:248`), not 80. `https_redirect_middleware` redirects every non-HTTPS request and has no exemption
  for any path.

## 2. What `instant-acme` 0.8.5 offers (read from its README and source in the local cargo registry, 2026-11-28)

RFC 8555 client; ARI renewal information (RFC 9773) and profiles as extensions; account credentials serialisable for storage; external account
binding; revocation; P-256 ECDSA account keys only; `ring` or `aws-lc-rs` backends (ring chosen here); `ChallengeType` has `Http01`, `Dns01`, `TlsAlpn01`
(and a device-attest variant it marks experimental). Account creation, `new_order`, order polling and finalisation are on `Account`/`Order`.
NOT read: the full order/finalise flow API surface beyond `Account` (`new_order`, `order`, `renewal_info`, `revoke`); the crate's `examples/` were not run.

## 3. Decisions proposed

1. **Challenge: HTTP-01 first.** It needs only an HTTP path on the port the CA reaches, which is port 80 (the CA does not choose the port; not re-verified
   against the RFC in this note, so cite RFC 8555 section 8.3 in review). Lightbulb's default HTTP port is 8080, so the operator must bind 80 or map 80 to
   the HTTP listener; the config must say so and startup must refuse (not silently skip) when `Acme` is configured and the HTTP listener is not on a port the
   operator has declared reachable on 80. TLS-ALPN-01 (443 only, special cert via `ResolvesServerCert`) is the second challenge, for hosts that cannot open 80.
   DNS-01 (wildcards, no inbound port) needs a DNS provider API per provider: out of scope for v1; wildcard domains are refused with a message naming DNS-01.
2. **Serve the challenge before the HTTPS redirect.** Route `GET /.well-known/acme-challenge/{token}` from `AcmeChallengeHandler`, mounted OUTSIDE
   `https_redirect_middleware` (the CA validates over plain HTTP and a redirect to HTTPS would fail it). Today the middleware has no exemption, so this is a
   required change, with a test that a challenge request on the plain listener is answered, not redirected, while any other path still is.
3. **Renewal without restart.** Replace the one-shot `ServerConfig` with a `rustls::server::ResolvesServerCert` holding the current certificate behind a
   swappable cell; a background task renews when the cert is inside a configured window (default 30 days, matching `is_certificate_valid`) and swaps it.
   ARI (`renewal_info`) is a refinement: it needs `instant-acme`'s `time`/`x509-parser` features, which would be new feature flags and dependencies: decide in review.
4. **Account key and credentials.** Persist `AccountCredentials` (serde) in `cache_dir`, created with owner-only permissions on Unix; on Windows say plainly that
   file ACLs are the operator's. Never log the key. The account is created once per directory URL.
5. **Staging by default.** `directory_url` has no default today; the sample config uses the Let's Encrypt staging directory, production is an explicit choice
   (rate limits and exact figures NOT read here: cite Let's Encrypt's public docs in review).
6. **Failure behaviour.** A failed renewal keeps serving the current certificate and logs at ERROR with the days left; startup with no certificate and a failed
   issuance refuses (as #358). The `allow_self_signed_fallback` opt-in stays and is documented as for development.
7. **Auth and scope:** the challenge route serves only tokens the handler holds, returns 404 otherwise, and is the only unauthenticated route this adds.

## 4. Test plan (no real CA in CI)

- Unit: challenge route (answered not redirected; unknown token 404; other paths still redirect); the swappable resolver serves the new cert after a swap; the
  renewal window arithmetic.
- Integration against a local ACME test server: Pebble (Let's Encrypt's own test CA) in a container on a self-hosted runner, following the portfolio rule for tests
  that cannot run on GitHub (never `#[ignore]`); Pebble availability on this box is NOT checked.
- Manual: one issuance against the staging directory with a real domain, recorded with date, domain class and directory URL. Nothing like this has been run.

## 5. Slices

1. Challenge route + exemption from the redirect, with tests (no CA needed).
2. Account + order flow with `instant-acme` against Pebble; cache the issued cert; startup issues when nothing is cached.
3. Swappable resolver + renewal task.
4. Staging run; docs (`README` ACME section, `docs/CONFIGURATION.md`); then production is allowed.
5. TLS-ALPN-01. DNS-01 and ARI are separate rows.

## 6. Not measured, stated plainly
- Any issuance, renewal or challenge validation against any CA, Pebble included.
- Whether port 80 can be bound or mapped on the deployments this serves.
- `instant-acme`'s order-flow API beyond the signatures listed in section 2.
- Let's Encrypt rate limits and the RFC 8555 text; both to be cited from the public documents when the slices are built.

— lane: lightbulb
