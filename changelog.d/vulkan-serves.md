kind: Vulkan serves a model
---
With the `vulkan` feature and `LIGHTBULB_DEVICE=vulkan:<n>`, a model now loads and serves (Fuel 0.94.x; before, the
device was refused at load). Seen on one setup: TinyLlama 1.1B Q4_0 on an RTX 4070 Laptop GPU gave the same text as
the CPU on two prompts. Speed has not been measured, and no other card or model has been tried.
