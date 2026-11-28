kind: docs: ROADMAP records the GPU prefill profile; bench LB_ARMS knob
---
ROADMAP P0-1 (a) now says why the GPU retention run is inconclusive: Fuel paged prefill is one token per forward and launch-bound (nsys, n=1, SmolLM2-135M f16). `prefix_sharing_bench` gains `LB_ARMS=off|on` (run one arm, for profiling) and prints the device it chose. Example and docs only.
