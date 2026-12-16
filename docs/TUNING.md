# Performance tuning

What each performance setting changes in a running server. Written from the source on 2026-12-13. **Nothing here was
measured**, so this gives no speed figures and recommends no values. All settings are environment variables, read at
startup; the full list and defaults are in [CONFIGURATION.md](CONFIGURATION.md).

## Device

`LIGHTBULB_DEVICE` chooses the serving device (`auto`, `cpu`, `cuda:<n>`, `vulkan:<n>` or part of a device name). CUDA
needs a build with the `fuel-cuda` feature and Vulkan one with `vulkan`; `auto` never chooses Vulkan. Embedding models
have their own setting, `LIGHTBULB_EMBEDDING_DEVICE` (default `cpu`).

## KV cache size

When a model loads, its KV pool is sized as:

    LIGHTBULB_MODEL_MAX_BATCH_SIZE x ceil(LIGHTBULB_MODEL_CONTEXT_LENGTH / 16) blocks of 16 positions

With the defaults (16 and 4096) that is 4096 blocks: enough for 16 requests that each use the whole context. Raising
either setting raises the memory the pool can take; how many bytes a block costs depends on the model.

**A full pool fails a request; it does not queue it.** A request is admitted without reserving blocks. If the pool runs
out while it is being processed, that request ends with an error and the others carry on. If long requests under load
fail this way, raise the batch size (memory permitting) or lower the context length.

`LIGHTBULB_MODEL_CONTEXT_LENGTH` also bounds each request: when prompt plus `max_tokens` would not fit, `max_tokens` is
cut to what is left and a warning is logged.

## Serving a SafeTensors model in bf16 (opt-in)

By default a SafeTensors directory is widened to f32 at load (about 4 bytes per weight) and the KV pool is f32. Setting
`LIGHTBULB_SERVING_PRECISION=bf16` instead keeps a bf16 checkpoint's projection matrices bf16 and uses a bf16 KV pool,
which roughly halves the projections and the KV bytes (the embedding and the norm gains stay f32). The startup memory
check counts them that way.

What it costs: bf16 weights run in Fuel's **promoted regime**: an upcast is inserted at every matmul that mixes bf16 and
f32 (155 promoting casts per realize on TinyLlama 1.1B, as measured by Fuel), and accumulation differs from the f32 path.
Logits are therefore not equal to the default path's, and the f32 parity goldens do not apply. The tests pin separate
bf16 tokens on a tiny synthetic model; no speed, memory or divergence figure has been measured on a real model yet.
A `.gguf` ignores the setting (a warning is logged). Leave it unset unless memory is the limit.

## Batching

Every live request advances on every pass of the serving loop. `LIGHTBULB_MODEL_MAX_BATCH_SIZE` is the largest batched
forward those requests are split into. It is not a limit on how many requests run at once.

The `X-Lightbulb-Priority` request header (`low`, `normal`, `high`, `critical`) sets the order in which requests are
served within a pass, and so which of them reaches free blocks first when the pool is tight. It does not make a lone
request faster.

## Queue

`LIGHTBULB_MODEL_MAX_QUEUE_DEPTH` (default 32) bounds the jobs waiting to reach a model's thread; a full queue answers
`503`. The thread empties it at the start of each pass, so it fills only when requests arrive faster than passes finish.

## Shared prompt prefixes

- `LIGHTBULB_PREFIX_SHARING` (on by default): a request reuses the KV blocks of a running request whose prompt starts
  the same way.
- `LIGHTBULB_PREFIX_RETENTION_BLOCKS` (default 0): also keeps up to this many blocks of a finished prompt, so that a
  later request with the same start, such as a shared system prompt, can skip computing it. Retained blocks are released
  when a live request needs them.

Hybrid models do not share prefixes. See [PREFIX-CACHE-DESIGN.md](PREFIX-CACHE-DESIGN.md).

## Memory budget: refusing requests early

The chat and completion routes estimate each request before queuing it and answer `503` (`server_busy`) when the
estimate exceeds what is left of a configured budget:

    estimate = LIGHTBULB_MEMORY_PER_SLOT_BASE
             + (prompt characters / 4 + max_tokens, or 100 if unset) x LIGHTBULB_MEMORY_PER_TOKEN
    left     = LIGHTBULB_MAX_MEMORY_BYTES x (1 - LIGHTBULB_MEMORY_SAFETY_MARGIN) - estimates of running requests

The per-slot and per-token figures are settings, not measurements of the loaded model, and the budget is separate from
the KV pool above: passing this check does not reserve pool blocks. If requests are refused with a message about the
"configured budget", this is the check that refused them.

It is not the check that a model fits its device before loading (`LIGHTBULB_ALLOW_OVERSIZE_MODEL` overrides that one),
which reads the device itself.

## Watching it

`/metrics` (Prometheus) reports request counts and durations, queue depth and host memory. The admin API under
`/v1/lightbulb/admin/` also reports slot and prefix-cache figures. The log warns when a request's `max_tokens` is cut.
