kind: **BREAKING**: Fuel 0.95.0; a device plan for Laguna S 2.1; `ConnectionPool::get` fixed; deployment, architecture and tuning guides
---
A note on what serving Poolside's Laguna S 2.1 needs (ROADMAP I1), written from the Q4_K_M file's header and Fuel 0.94.2's
source. Nothing was run.

`ConnectionPool::get` no longer returns "Connection pool exhausted". Only a pool made with `max_size` 0 could return it; that
pool now calls `create`, like any other with nothing idle. `max_size` limits idle connections, as documented. `get` also
releases the pool's lock before it calls `create`, so a slow `create` no longer blocks other callers.

`docs/DEPLOYMENT.md`: running a server others can reach (ROADMAP D2), written from the source. `QUICKSTART.md` no longer asks for
`sqlx migrate`, and names the `fuel-cuda` feature and the pinned toolchain.

`docs/ARCHITECTURE.md`: how a request travels through the server and which library modules it does not use (ROADMAP D2).

`docs/TUNING.md`: what each performance setting changes, written from the source; nothing was measured (ROADMAP D2).

Fuel 0.94.2 to 0.95.0 (breaking in Fuel). The measurements this entry cites were taken before the bump.
