kind: Fixed
---
The memory preflight now counts a SafeTensors model's weights as the f32 they are loaded as, read from the files'
headers, instead of by their size on disk. A bf16 checkpoint was under-counted by half (TinyLlama 1.1B: 2.05 GB
reported against about 4.10 GB loaded), so a GPU that cannot hold the weights could pass the check.
