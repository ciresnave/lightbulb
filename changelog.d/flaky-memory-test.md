kind: test only
---
The admin scheduler-stats test no longer fails when other processes move system memory by more than 10% between its
two readings: it samples memory on both sides of the request and retries a reading that falls outside that bracket.
