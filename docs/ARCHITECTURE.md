# Architecture

How a request travels through Lightbulb, and where each part lives. Written from the source on 2026-12-13; nothing here was
measured. Settings are in [CONFIGURATION.md](CONFIGURATION.md), running a server others can reach in
[DEPLOYMENT.md](DEPLOYMENT.md).

## The layers

| Directory | What it holds |
|---|---|
| `src/api/` | HTTP: routes, authentication, rate limits, audit log, chat templates, model selection and loading. |
| `src/engine/` | The job and channel types between HTTP and a model, and the loop that drives a batched scheduler. It does not name a backend. |
| `src/model_fuel/` | The serving path on [Fuel](https://crates.io/crates/fuel): loaders, device choice, the serving thread, the scheduler adapter, prefix reuse. |
| `src/cache/` | Cache policies, prefix statistics and the tiered store. |
| `src/gguf/` | Lightbulb's own GGUF reader (architecture detection and tokenizer extraction). |

Fuel supplies the tensors, the forward pass and the KV block allocator. Lightbulb decides which request runs, which token
is picked, when to stop and what to keep cached.

## Threads

The HTTP side runs on Tokio. Each loaded chat model has one dedicated thread (`model_fuel::model_runner::ModelRunner`) that
owns the model and its caches. The two sides share no tensors. They talk over channels:

- **Jobs:** a bounded channel of `InferenceJob`. A handler uses `try_send`, so a full queue is refused with `503` instead
  of blocking the request.
- **Replies:** each job carries its own response channel, either one complete result or a stream of `StreamItem`.
- **Control:** a second channel, used by the admin cache-clear route, so only the serving thread writes its cache index.

Dropping every job sender ends the thread once its active work is done. That is how a model is unloaded.

## A chat or completion request

1. **Middleware** (`src/api/server.rs`), outermost first: request metrics, CORS and tracing, the body-size limit, audit
   log, a per-connection attempt limiter, authentication, per-key rate limit. `/health`, `/health/ready` and `/metrics`
   sit outside the authentication stack.
2. **Model selection** (`api::model_select`): the request's `model` name picks a registry entry. With a model manager, an
   unloaded model is loaded first, evicting idle ones if the device needs the room (`api::manager`,
   `engine::eviction`). The request holds a lease, so a model in use is not evicted.
3. **Prompt** (`api::chat_template`): chat messages are rendered with the model's template, resolved once when the model
   was loaded.
4. **Queue:** the handler builds an `InferenceJob` and sends it to that model's thread.
5. **Scheduling** (`engine::scheduled_runner`): each pass of the loop takes control messages, admits the waiting jobs,
   then advances every active session by one step. Admission reserves no KV blocks: a session that finds the pool full
   later ends with an error, alone ([TUNING.md](TUNING.md)).
6. **Reply:** the handler turns the result or the stream into the OpenAI response shape.

## The serving thread

`model_fuel::scheduled_llama_engine` loads the checkpoint and wraps it in Fuel's paged KV scheduler
(`model_fuel::scheduler_driver_paged`). What it loads depends on the path:

| Model path | `general.architecture` | Loader |
|---|---|---|
| SafeTensors directory | (Llama only) | `loader.rs`, `loader_f32.rs` |
| GGUF file | Llama | `loader_gguf.rs` |
| GGUF file | Qwen3 | `loader_gguf_qwen3.rs` |
| GGUF file | Laguna | `loader_gguf_laguna.rs` |
| GGUF file | `qwen35` | Recognised and refused: no loader yet (ROADMAP F10). |

Any other architecture is refused by name. A split GGUF is opened from its first shard (`gguf_shards.rs`). Before a loader
allocates, `preflight.rs` asks the device whether the weights can fit.

The device (CPU, CUDA or Vulkan) is chosen in one place, `model_fuel::device`.

## Embeddings

`/v1/embeddings` and Ollama's `/api/embed` share one path. An embedding model is a directory of Hugging Face files, not a
GGUF, and has no serving thread or job queue ([F3-EMBEDDINGS-DESIGN.md](F3-EMBEDDINGS-DESIGN.md)).

## Persistence

With `DATABASE_URL` set, PostgreSQL holds API keys (as SHA-256 hashes), sessions, usage and attempt counts and the audit
log (`migrations/`); migrations run at startup (`api::persistant_migrate`). Without it the server starts only with
`--no-auth` on a loopback address, which leaves authentication, rate limits and audit logging off.

## In the library, not in the server

`src/engine/` also exports modules that no HTTP route and no part of the serving path calls, among them decomposition,
the knowledge base, context compression and injection, the MoE router, state persistence and the streaming context.
Their presence in the crate does not mean the server does these things: the
`/v1/lightbulb/{knowledge,reasoning,state,tools}/*` routes answer `501 Not Implemented`.
