# Laguna S 2.1: device plan (ROADMAP I1)

Read 2026-12-13: the header of `poolside/Laguna-S-2.1-GGUF`, `laguna-s-2.1-Q4_K_M.gguf` (96,031,829,760 bytes), and
Fuel 0.94.2's `lazy_laguna.rs` and `lazy_laguna_gguf.rs` (the table below is from that reading). S 2.1 had not been downloaded or run then; it ran on the CPU on 2026-12-14 (below).

## What the file holds

814 tensors, 48 layers, 256 experts (10 used per token), layer 0 dense. "Q4_K_M" names the file, not every tensor:

| Part | Type in file | GiB as Fuel 0.94.2 holds it |
|---|---|---|
| Experts, layers 1-39 | Q4_K | 49.4 |
| Experts, layers 40-47 | **BF16** | 36.0 |
| Attention | Q8_0 | 2.8 |
| Embeddings (become f32) | Q8_0 | 1.1 |
| Shared experts, output, dense MLP, norms, router | Q8_0 and F32 | 1.0 |
| **Total** | | **90.3** |

Weights only: no KV cache, no scratch. The same count gives 19.5 GiB for XS 2.1, whose measured peak working set was
22.2 GB (20.7 GiB). XS 2.1's experts are all Q4_K or Q6_K.

## What still stands in the way

Read 2026-12-14 from Fuel's changelog for 0.95.0 and 0.95.2, the versions lightbulb takes.

Fuel now borrows the Q4_K, Q6_K and BF16 expert stacks from the file mapping (0.95.0), indexes BF16 stacks on the CPU
and Vulkan, so layers 40-47 run the selected experts only, and has a CUDA `indexed_qmatmul` binding for all three
formats, with BF16 computed on the host (0.95.2). That leaves:

1. **Memory on a GPU.** 90.3 GiB of weights does not fit one card, or this box's 63 GiB of RAM.
2. **No placement.** A model is served on one device.
3. **Speed on the CPU.** It runs, paging weights from disk (2026-12-14, Fuel 0.95.2, 63 GiB of RAM, the server's working
   set capped at 20 GB): one token in 35 s, then 16 tokens in 80 s, about 5 s a token. The text was a plausible
   continuation of the Python prompt; it was not compared with a reference implementation.

## What Fuel would need

Placement across devices: whole layers per card is enough, since the expert layers are alike in size (1.3 GiB for
layers 1-39, 4.6 GiB for 40-47).

## What lightbulb does, and when

Nothing on the GPU side is worth building before placement. Then: a per-layer assignment computed from the header's
tensor sizes, the preflight and KV budget per device (L2 and L4 of `2026-10-30-l2-l4-l5-hybrid-device-design.md`), and
a selector that names more than one device. Until then the preflight refuses S 2.1 on a GPU it cannot fit, and on the
CPU only warns.
