kind: docs: an OpenAPI description of the HTTP API
---
`docs/openapi.json` (OpenAPI 3.1, hand-maintained) describes the routes the server serves: the OpenAI-compatible
and Ollama-shaped endpoints, the admin API, the reserved extension routes that answer 501, and health and metrics
(ROADMAP A11). It is a file in the repository; no route serves it. A test fails when its paths or methods differ
from the router's. The request schemas in it are not checked by that test.
