# Pebble rig for the ACME issuance test

A local ACME test CA, so issuance can be tested with no real CA and no network.

- **Pebble** (Let's Encrypt's test CA): `ghcr.io/letsencrypt/pebble@sha256:ddf230642b1a584f519f32e347de1b05a6e4c1f6c35c1863b33effeab5f78199`
- **pebble-challtestsrv** (answers DNS for the test name): `ghcr.io/letsencrypt/pebble-challtestsrv@sha256:0152c8cb506e2ecba2900ed47d23932e27e3e6575a7d2c8ef93c7719ee3dea4c`

Both are pinned by digest (read with `docker images --digests` on 2026-11-29 and 2026-12-02), not by tag, so the test is reproducible.
`certs/pebble.minica.pem` is Pebble's own public test root (`/test/certs/pebble.minica.pem` inside the pinned image; Pebble is MPL-2.0, https://github.com/letsencrypt/pebble), copied out of the image and committed with `git add -f` because `*.pem` is ignored here; it is used ONLY by the test, through
`Account::builder_with_root`, and never in a product code path.

## Run

```text
# the address of THIS machine as seen from a container (not the hosts-file entry, which can differ)
docker run --rm <any image with sh> sh -c "getent hosts host.docker.internal"        # 192.168.65.254 on Docker Desktop
LIGHTBULB_HOST_IP=<that address> docker compose -f tests/pebble/docker-compose.yml up -d
LIGHTBULB_PEBBLE_URL=https://localhost:14000/dir cargo run --example acme_pebble_issue
docker compose -f tests/pebble/docker-compose.yml down
```

Pebble validates HTTP-01 by resolving the test name through challtestsrv (every name maps to `LIGHTBULB_HOST_IP`, IPv4 only:
`-defaultIPv6 ""`) and connecting to that address on port 5002, where the example runs Lightbulb's plain-HTTP challenge responder.
The host firewall must let a container reach port 5002 on the host.

Safety: the example (and any test built on it) aborts unless the directory URL is a loopback address, so it can never be pointed at
a real CA. Without `LIGHTBULB_PEBBLE_URL` it prints a SKIPPED notice and does nothing (it is not `#[ignore]`).

The Rust test `acme_issue::tests::issues_one_certificate_from_a_local_pebble` does the same through the product's `acme_issue::issue`,
trusting only Pebble's root (`Account::builder_with_root`); without `LIGHTBULB_PEBBLE_URL` it prints a SKIPPED notice (hosted CI shows
that), and on this box's self-hosted runner it runs with the rig up. Install the ring provider explicitly at startup when both rustls
backends are present (`acme_issue::ensure_crypto_provider`).

Measured 2026-12-02 (one run each, this machine): one certificate for `lightbulb-test.example`, a chain of 2 certificates, from the
example and from the test. Measured 2026-12-04: the test also issues a second certificate while another listener holds port 5002 (the renewal shape), passing. Not measured: the 12-hour renewal loop, more than one name, a second account, any real CA.
