kind: **BREAKING**: the client address behind a trusted proxy is read from the right of `X-Forwarded-For`
---
With `LIGHTBULB_TRUSTED_PROXIES` set, the per-address limiters now use the right-most `X-Forwarded-For` entry that is not a
listed proxy, across every header line. Before, they used the first entry of the first line, which is not necessarily the one
the proxy added. Behind a chain of proxies, list every proxy in `LIGHTBULB_TRUSTED_PROXIES`.
