kind: GGUF reader limits
---
The GGUF header reader now does all its reads through one bounds-checked helper and applies explicit limits to the sizes
and nesting it takes from a file. Files that load today load unchanged. Covered by new unit tests.
