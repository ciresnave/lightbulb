kind: test: retention pinned-block accounting is checked against the pool; ROADMAP records the KV cost
---
Adds a test that compares RetainedStore::pinned_blocks with the blocks the pool actually holds after the donor departs (control: retention off returns all blocks); measured equal on the tiny model. ROADMAP P0-1 (a) records the per-model KV cost as arithmetic and what is still unmeasured. Test and docs only.
