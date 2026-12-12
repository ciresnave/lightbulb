kind: **BREAKING**: Fuel 0.91.0; Vulkan device selection
---
The Fuel crates move from 0.89.6 to 0.91.0 (`fuel::Device` is part of the public API). No source change was needed.

With the `vulkan` feature, `model_fuel::device::select` now lists Vulkan devices and acts on `LIGHTBULB_DEVICE=vulkan:<n>` or a device name (ROADMAP F6); until now it ignored them. **No model serves on Vulkan yet**: Fuel cannot yet make a tensor on a Vulkan device (seen with 0.89.6 on an RTX 4070 Laptop GPU with TinyLlama 1.1B Q4_0, which the CPU serves), so choosing one is refused at load with that reason. `auto` still chooses CUDA or the CPU and never Vulkan, and a name both backends list means the CUDA entry. The load preflight reads the Vulkan device's listed total memory.
