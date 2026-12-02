kind: api: a loaded SafeTensors chat model is listed by /v1/models; README quickstart rewritten
---
With a models directory, `GET /v1/models` listed only `.gguf` files and embedding models, so a loaded SafeTensors chat model was missing (`data: []`) although it answered requests; every loaded chat model is now listed (test red first). `cargo run` starts the server (`default-run`). The README quickstart names a model, a pinned download, the expected output and the two model layouts; its model files and requests were run on CPU on Windows.
