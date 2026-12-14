# Laguna S 2.1: device plan (ROADMAP I1)

Read 2026-12-13: the header of `poolside/Laguna-S-2.1-GGUF`, `laguna-s-2.1-Q4_K_M.gguf` (96,031,829,760 bytes), and
Fuel 0.94.2's `lazy_laguna.rs` and `lazy_laguna_gguf.rs`. **S 2.1 has not been downloaded or run.**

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

## Why it does not run well today

1. **The BF16 layers run every expert.** Fuel keeps an expert stack whole, and runs only the selected experts, when
   all three of a layer's stacks are Q4_K or Q6_K. Otherwise it splits them and evaluates all 256, giving the
   unselected ones weight zero. By the shapes (each expert is 3 x 3072 x 1024 weights), the eight BF16 layers cost
   about 19.3 billion multiply-adds per token; the other 39 expert layers together cost about 3.7 billion.
2. **Memory.** Fuel reads each tensor into memory it owns. 90.3 GiB does not fit this box's 63 GiB of RAM.
3. **Cards.** The CUDA backend has no `indexed_qmatmul`; the CPU and Vulkan backends do (Vulkan: Q4_K and Q6_K).
4. **No placement.** A model is served on one device.

## What Fuel would need, in the order that unblocks most

1. Stacked BF16 experts with an indexed BF16 kernel, so layers 40-47 run 10 experts, not 256. Converting them to f32
   instead would double their 36 GiB.
2. A way to hold expert weights without a second full copy (borrow the mapping, or place them on devices directly).
3. Placement across devices: whole layers per card is enough, since the expert layers are alike in size (1.3 GiB for
   layers 1-39, 4.6 GiB for 40-47).
4. `indexed_qmatmul` on CUDA, for the P40s.

## What lightbulb does, and when

Nothing is worth building before item 3. Then: a per-layer assignment computed from the header's tensor sizes, the
preflight and KV budget per device (L2 and L4 of `2026-10-30-l2-l4-l5-hybrid-device-design.md`), and a selector that
names more than one device. Until then the preflight refuses S 2.1 on a GPU it cannot fit, and on the CPU only warns.
