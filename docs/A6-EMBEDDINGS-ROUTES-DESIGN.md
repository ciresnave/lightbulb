# A6: embeddings routes (`/v1/embeddings` and Ollama `/api/embed`): design note

Status: DESIGN, no code in this note. Opened 2026-11-28 (lane: lightbulb). Builds on `docs/F3-EMBEDDINGS-DESIGN.md`
(the OpenAI route, shipped for one model in #345); this note adds the Ollama route and states what Fuel can and cannot
serve today. Ruling that opens it, relayed by pm-kernels (not read by me in the PM's own words): the PM reopened A6 with
EMBEDDINGS FIRST because the 2026-10-25 deferral ("only when the Cherry census needs it") was demand-gating
(`CIRESNAVE-EXPECTATIONS.md` 6.31); `responses` stays in A6, after embeddings.

## 1. What exists at `d83a48e` (read from the tree)

- `POST /v1/embeddings` (`src/api/openai/mod.rs:28`), request type `EmbeddingRequest {model, input, encoding_format?, dimensions?, user?}`
  (`embeddings.rs:20`), serving ONE model: nomic-embed-text-v1.5 from a safetensors directory (`nomic_embedder.rs`,
  `embedding_models.rs`), on CPU or CUDA (`LIGHTBULB_EMBEDDING_DEVICE`).
- No Ollama-shaped route: `grep` for `/api/embed`, `/api/embeddings`, `/api/tags` in `src/` finds nothing (control: the same
  search for `"/v1/embeddings"` finds `openai/mod.rs:28`).
- Chat serving is GGUF only (`llama`, `qwen3`, `laguna`). Every embedding path is new to Lightbulb.

## 2. What Fuel can and cannot serve (FINDINGS, not exclusions)

Source: Fuel lane `[FINDING] pooled-embedding-surface` at fuel `origin/main@66b462902` (symbol grep with a positive control,
no device run; verified a second time by pm-kernels) and Fuel's design note `docs/design-notes/2026-11-26-row175-gguf-encoder-embeddings.md`
(ROADMAP row 173 in Fuel, provisional number).

| family / model | pooled vector from Fuel? | loads from | status for Lightbulb |
|---|---|---|---|
| `lazy_stella_v5` | YES: mean over mask + embed head + L2 (`forward_with_mask`) | safetensors | CAN (not wired) |
| `lazy_nvembed_v2` | YES: latent-attention + mask-weighted mean + L2 | safetensors | CAN (not wired) |
| `lazy_nomic_bert`, `lazy_bert`, `lazy_jina_bert`, `lazy_modernbert`, `lazy_distilbert`, `lazy_xlm_roberta` | NO: unpooled hidden states; mean/CLS + L2 is the caller's | safetensors | CAN with Lightbulb-side pooling (nomic-bert-v1.5 already does, #345) |
| any decoder (`fuel-model-llama` `forward_hidden*`, smollm3, llama_full) | NO pooled API; hidden states take an `lm_head` anchor written for training | safetensors / GGUF | CANNOT cleanly yet (caller-side last-token pooling would work but is not a supported API) |
| every GGUF encoder (bge, MiniLM, nomic-embed-text, mxbai, arctic) | n/a: no loader | GGUF | **CANNOT**: GGUF arch dispatch has no Bert/NomicBert variant, and no loader reads `<arch>.pooling_type` (`grep -i pooling` over fuel-loaders/formats/model-core: 0 hits; control: finds `lazy_clip.rs`) |

Consequence: **the models an Ollama user actually has pulled (`nomic-embed-text`, `bge-*`, `mxbai-embed-large`, `all-minilm`,
`snowflake-arctic-embed`) are GGUF files and cannot be loaded by Lightbulb until Fuel's GGUF-encoder slice 1 lands.** Fuel's
stated slice 1: CPU f32, bert-family `bge-small-en-v1.5` f16 first (pooling_type 2 = CLS), then slice 2 nomic-bert + MiniLM; parity
against llama.cpp-as-served-by-Ollama on the same GGUF bytes, tolerance set between a measured noise floor and the nearest
sabotage. Scheduled behind Fuel's dependency chain (their message of 2026-11-28 20:05Z). **Nobody has measured parity against
reference embeddings on real weights yet.** Until it does, any "Ollama-compatible embeddings" claim is unmade.

## 3. The two routes

Both are thin handlers over ONE embedding core (tokenize, forward, pool, normalise, optional Matryoshka, usage). They differ only in
request/response shape and error body.

### 3.1 `POST /v1/embeddings` (OpenAI shape): exists; unchanged by this note
See F3. Shape was taken from the OpenAI reference by the F3 author; this note did not re-fetch it.

### 3.2 `POST /api/embed` (Ollama shape): new
Source for the shape: Ollama's `docs/api.md`, section "Generate Embeddings" (`https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md`,
read 2026-11-28 by a fetch agent in full, in two parts; it notes the docs are moving to `https://docs.ollama.com/api`, not fetched).
Ollama's `docs/openai.md` returned HTTP 404 at that path, so Ollama's own `/v1/embeddings` notes are NOT read.

- Request: `model` (string); `input` (a string or a list of strings; the docs also allow media objects with `text`/`image`/`audio`,
  and say `video` "is not currently accepted"); `truncate` (docs: "Returns error if `false` and context length is exceeded. Defaults to `true`");
  `options` (Modelfile parameters); `keep_alive` (default `5m`); `dimensions`.
- Response: `model`, `embeddings` (array of vectors, one per input), `total_duration`, `load_duration`, `prompt_eval_count`
  (the docs' example: one input of 8 tokens gives `prompt_eval_count` 8).
- Legacy `POST /api/embeddings` is marked "superseded by `/api/embed`": takes `prompt`, returns a single `embedding`.

Decisions proposed (each reviewable):
1. `input`: string or list of strings. A media object (`image`/`audio`) or an unsupported element is a typed 400 naming the element, never dropped.
   An empty list is a 400.
2. `truncate`: honour Ollama's default (`true`): cut each input at the model's `max_position` keeping the closing special token; `false` is a
   400 when over length. This DIFFERS from our `/v1` route (which rejects over-length and never truncates, F3); the difference is the API's, stated in
   the docs, so each route follows its own API's contract. `prompt_eval_count` counts tokens AFTER truncation, including special tokens.
3. `dimensions`: same rule as F3: only for Matryoshka models, and layer-norm over the full width BEFORE truncating (nomic v1.5); other models 400.
4. `options` and `keep_alive`: accepted. `options` keys that do not change an embedding (temperature, seed, ...) are ignored; a key that would
   change the result (e.g. `num_ctx` below the input) is honoured or rejected, not ignored: list to be fixed in review. `keep_alive` maps to the
   existing model manager lease (F2); `0` unloads after the call. NOT yet verified against Ollama's behaviour beyond the doc text.
5. Timings: `total_duration` and `load_duration` are real measurements of this call (nanoseconds is the Ollama convention; the section read does
   not state the unit, so confirm against a live Ollama before shipping).
6. Errors: a model that has no embedding row/head is a typed 400, `model "<name>" does not support embeddings`. The error BODY shape for `/api/*`
   (Ollama uses `{"error": "..."}` as far as I know) is NOT read from the docs here; confirm before shipping, do not reuse the OpenAI error body by default.
7. Auth: same middleware as `/v1/*`.
8. `/api/embeddings` (legacy): a later one-line shim over the same core (`prompt` to a single-element input, `embedding` = first vector). Old clients use it; the
   docs do not say whether its vectors are normalised, so the shim waits for the live check in section 5.

### Normalisation and pooling
The "Generate Embeddings" section read does NOT state whether vectors are L2-normalised. Not stated, not measured. The per-model table of F3 stays the
authority (pooling and normalise per model, from the model's own config); Fuel's `normalized()` flag request covers models that want raw vectors.
To measure: Ollama 0.40.17 is installed on this box and is running, but NO embedding model is pulled (`ollama list`: none of nomic/bge/minilm/mxbai), so I
did not measure it; Fuel's parity harness will pull one.

## 4. Batching
Today an input list is a loop of single-sequence forwards in order (correct, not fast); the cap on list length bounds latency (F3). Fuel's slice 1 adds a
padded `B`-sequence batch with a mask (their note). Lightbulb moves to it when it exists; padding-invariance (N padded = N singleton within tolerance) is
Fuel's stated control and must be re-checked here on the route.

## 5. Slices and dependencies
- **A (no Fuel dependency, can start now):** the `/api/embed` handler over the EXISTING nomic-embed-text-v1.5 safetensors path, with the shape decisions
  above and tests (red first): list input, single input, media object 400, `truncate` true/false over length, `dimensions`, unknown model 400, a chat model named
  as an embedder 400. Open question: Ollama users say `nomic-embed-text`; our model is the v1.5 safetensors directory. Whether the name aliases (and
  which version Ollama's `nomic-embed-text` is) must be checked; a wrong alias is a silently different model.
- **B (needs Fuel slice 1):** GGUF bge-small / MiniLM through the same core, with a parity measurement on this route against Ollama on the same GGUF bytes.
- **C (needs Fuel slice 2):** nomic-embed-text GGUF (nomic-bert, fused qkv, gated ffn, rope), then mxbai / bge-m3 / arctic.
- **D:** `responses` (A6's other half), after embeddings.
- Live check (before shipping A): pull one small embedding model into the local Ollama and record, with the Ollama version, the exact response (field set,
  duration unit, normalisation, truncate behaviour, error body). A cheap pre-measurement; Fuel offered the same for their harness.

## 6. Not measured, stated plainly
- Parity of any Lightbulb or Fuel embedding against a reference on real weights (Fuel's harness, not yet built).
- Ollama's actual `/api/embed` behaviour on this box (no embedding model installed).
- Ollama's `/v1/embeddings` notes (`openai.md` 404 at the tried path).
- Which Ollama `nomic-embed-text` version maps to our safetensors model.

— lane: lightbulb
