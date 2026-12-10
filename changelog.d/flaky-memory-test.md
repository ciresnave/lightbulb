kind: test and docs only
---
The admin scheduler-stats test no longer fails when other processes move system memory by more than 10% between its
two readings: it samples memory on both sides of the request and retries a reading that falls outside that bracket.

Every public item in `src/api/admin.rs` now has a doc comment (ROADMAP G5): `-W missing-docs` on the library goes
from 666 warnings to 619.
