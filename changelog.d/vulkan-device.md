kind: Added
---
With the `vulkan` feature, `model_fuel::device::select` now lists Vulkan devices and acts on `LIGHTBULB_DEVICE=vulkan:<n>` or a device name (ROADMAP F6); until now it ignored them. **No model serves on Vulkan yet**: Fuel 0.89.6 cannot make a tensor on a Vulkan device (seen on an RTX 4070 Laptop GPU with TinyLlama 1.1B Q4_0, which the CPU serves), so choosing one is refused at load with that reason. `auto` still chooses CUDA or the CPU and never Vulkan, and a name both backends list means the CUDA entry. The load preflight reads the Vulkan device's listed total memory.
