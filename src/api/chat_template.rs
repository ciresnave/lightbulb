// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resolve and render a model's chat template.
//!
//! `/v1/chat/completions` used to build its prompt as
//! `messages.map(|m| format!("{}: {}", m.role, m.content)).join("\n")` — once
//! in each of `openai/chat.rs`'s two handlers and once more in
//! `contracts/executor.rs` per retry attempt — which is not any model's
//! template. A chat model prompted that way behaves like a base model: it
//! continues text rather than answering, and does not reliably emit EOS.
//! Measured on TinyLlama-1.1B-Chat, EOS fired in 1 of 6 trials.
//!
//! This module exists to replace that join. Every prompt the server builds from
//! a message list renders through `ResolvedTemplate::render`, reached by way of
//! `openai/chat.rs`'s `build_prompt` (the two chat handlers) and its
//! `build_prompt_from_raw` (the contract loop, which re-renders per attempt
//! because it mutates the message list between them). Measured on TinyLlama,
//! the same request that previously ran its whole 64-token budget inventing a
//! Q&A transcript now answers `"The capital of France is Paris.</s>"` in 8
//! tokens and reports `finish_reason: "stop"`. The join survives only as the
//! fallback for a checkpoint no tier could resolve.
//!
//! Deliberately no line numbers in this doc — and deliberately no claims about
//! what some other module has not got to yet. The three earliest revisions
//! cited call sites by line and all three were stale within two commits; the
//! revision that replaced them instead asserted that `contracts/executor.rs`
//! "is still on the join", and that went stale two commits later, which is the
//! same failure wearing a different disguise. Describe what this module does;
//! another module's state is that module's to describe.
//!
//! A template is always paired with the special tokens it renders with — see
//! `SpecialTokens` and `ResolvedTemplate`. Handing `render` a literal
//! `"<s>"`/`"</s>"` is correct for the Llama-2 family and silently wrong
//! everywhere else, and it fails in the one way this module cannot detect: the
//! render succeeds, so nothing falls through and nothing is logged.
//!
//! # A rendered prompt must be tokenized with `add_special_tokens = false`
//!
//! Templates interpolate `bos_token` into the prompt **text** (Llama-3,
//! Llama-2, Mistral and Gemma all open with `{{ bos_token }}`). Tokenizers
//! whose `post_processor` is `TemplateProcessing` prepend BOS again when asked
//! for special tokens, so a templated prompt tokenized with
//! `add_special_tokens = true` reaches the model as `128000, 128000, 128006, …`
//! — a pair it never saw in training. HuggingFace tokenizes
//! `apply_chat_template` output with `add_special_tokens=False` for exactly
//! this reason.
//!
//! The signal therefore travels with the prompt rather than being decided at
//! the tokenizer: `openai/chat.rs`'s `BuiltPrompt` carries it, `InferenceJob`
//! and `RequestContext` forward it, and each backend passes it to its single
//! `encode` call. A legacy-join prompt and `/v1/completions`'s raw text carry
//! no special tokens of their own and still need `true`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

use crate::contracts::validation::RawMessage;

pub mod registry;

/// `strftime_now(fmt)`'s implementation, factored out so it can be tested
/// against an injected `now` rather than the real wall clock (see
/// `strftime_now_cache_tests` below) and so its date-granularity caching has
/// somewhere to live. See the call site in `render` for why this caches at
/// all.
fn cached_strftime_now(fmt: &str, now: chrono::DateTime<chrono::Local>) -> Result<String, String> {
    // chrono's formatter panics on an invalid specifier at Display time, so
    // the format string is validated before it is used.
    let items: Vec<_> = chrono::format::StrftimeItems::new(fmt).collect();
    if items
        .iter()
        .any(|i| matches!(i, chrono::format::Item::Error))
    {
        return Err(format!("strftime_now: unsupported format string {fmt:?}"));
    }

    static CACHE: LazyLock<Mutex<HashMap<String, (NaiveDate, String)>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let today = now.date_naive();
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rendered) = cache
        .get(fmt)
        .and_then(|(cached_day, s)| (*cached_day == today).then(|| s.clone()))
    {
        return Ok(rendered);
    }
    let rendered = now.format_with_items(items.into_iter()).to_string();
    cache.insert(fmt.to_string(), (today, rendered.clone()));
    Ok(rendered)
}

/// A JSON value as the template sees it.
///
/// Not `Value::from_serialize`: a dependency turns on serde_json's `arbitrary_precision`, under which a
/// number serializes to anything but serde_json as the map `{"$serde_json::private::Number": "2"}`.
fn template_value(json: &serde_json::Value) -> minijinja::Value {
    use serde_json::Value as Json;
    match json {
        Json::Null => minijinja::Value::from(()),
        Json::Bool(b) => minijinja::Value::from(*b),
        Json::Number(n) => n
            .as_i64()
            .map(minijinja::Value::from)
            .or_else(|| n.as_u64().map(minijinja::Value::from))
            .or_else(|| n.as_f64().map(minijinja::Value::from))
            .unwrap_or_else(|| minijinja::Value::from(n.to_string())),
        Json::String(s) => minijinja::Value::from(s.as_str()),
        Json::Array(items) => items.iter().map(template_value).collect(),
        // `from_pairs`, not `collect`: collected pairs become a sequence, and `message.role` is
        // then undefined.
        Json::Object(map) => minijinja::Value::from_pairs(
            map.iter()
                .map(|(k, v)| (k.as_str(), template_value(v)))
                .collect::<std::collections::BTreeMap<_, _>>(),
        ),
    }
}

/// `tojson` as `transformers` defines it for chat templates: Python's `json.dumps` with
/// `ensure_ascii=False`, so `, ` and `: ` separators and no HTML escaping. minijinja's own filter writes
/// no spaces, escapes `<`, `>`, `&` and `'`, and rejects the `ensure_ascii` argument.
///
/// Takes `ensure_ascii` and `indent`. Object keys come out in the order the value holds them, which for
/// request JSON is sorted.
fn tojson(
    value: minijinja::Value,
    kwargs: minijinja::value::Kwargs,
) -> Result<String, minijinja::Error> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;

    let json = write_json(&value, indent).map_err(|e| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
    })?;
    Ok(match ensure_ascii {
        Some(true) => escape_non_ascii(&json),
        _ => json,
    })
}

/// `value` on one line as `json.dumps` spaces it, or indented by `indent` spaces (at most 16).
fn write_json(value: &minijinja::Value, indent: Option<usize>) -> serde_json::Result<String> {
    let mut buf = Vec::new();
    match indent {
        Some(width) => {
            let pad = " ".repeat(width.min(16));
            let formatter = serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes());
            value.serialize(&mut serde_json::Serializer::with_formatter(
                &mut buf, formatter,
            ))?;
        }
        None => value.serialize(&mut serde_json::Serializer::with_formatter(
            &mut buf,
            PythonSpacing,
        ))?,
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Every non-ASCII character as `\uXXXX`. In JSON such a character can only occur inside a string, where the
/// escape means the same character.
fn escape_non_ascii(json: &str) -> String {
    let mut ascii = String::with_capacity(json.len());
    for c in json.chars() {
        if c.is_ascii() {
            ascii.push(c);
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                ascii.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    ascii
}

/// `json.dumps`'s default one-line separators.
struct PythonSpacing;

impl serde_json::ser::Formatter for PythonSpacing {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

/// Rewrite `{% generation %}`/`{% endgeneration %}` to `{% with %}`/`{% endwith %}`.
///
/// `generation` is a `transformers` extension that marks assistant text for training masks; when
/// rendering it only emits its body, in its own variable scope. minijinja cannot register new tags, and
/// `with` does exactly that. Only the tag name changes, so `-`/`+` whitespace markers keep their effect.
///
/// A textual rewrite: the same characters inside a string literal or a `raw` block are rewritten too.
fn generation_tags_as_with(source: &str) -> Cow<'_, str> {
    if !source.contains("generation") {
        return Cow::Borrowed(source);
    }
    let mut parts = source.split("{%");
    let mut out = String::from(parts.next().unwrap_or_default());
    for part in parts {
        out.push_str("{%");
        let body = part.strip_prefix(['-', '+']).unwrap_or(part).trim_start();
        let renamed = [("generation", "with"), ("endgeneration", "endwith")]
            .into_iter()
            .find(|(tag, _)| {
                body.strip_prefix(tag).is_some_and(|rest| {
                    let rest = rest.trim_start();
                    rest.strip_prefix(['-', '+'])
                        .unwrap_or(rest)
                        .starts_with("%}")
                })
            });
        match renamed {
            Some((tag, replacement)) => {
                out.push_str(&part[..part.len() - body.len()]);
                out.push_str(replacement);
                out.push_str(&body[tag.len()..]);
            }
            None => out.push_str(part),
        }
    }
    Cow::Owned(out)
}

/// Which tier produced the template.
///
/// Recorded rather than discarded because a name-matched guess and a probed
/// result are otherwise indistinguishable, and the first person to doubt the
/// template would have to redo the work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resolution {
    /// A sidecar file beside the checkpoint that records itself as the source.
    Sidecar,
    /// The `chat_template` field of the checkpoint's `tokenizer_config.json`.
    TokenizerConfig,
    /// Read from the `.gguf` file's own embedded metadata
    /// (`tokenizer.chat_template`). For a single-file checkpoint this is the
    /// model author's declaration, shipped with these weights — the same
    /// authority `TokenizerConfig` carries for a directory checkpoint.
    ///
    /// A distinct variant rather than reuse of `TokenizerConfig`: this module
    /// exists to record HOW a template was chosen, and labelling a template read
    /// from file metadata as having come from a JSON file is the quiet kind of
    /// wrong the sidecar's `evidence` field was introduced to prevent.
    GgufMetadata,
    /// Inferred from marker tokens in the checkpoint's added vocabulary.
    VocabSignature,
    /// A heuristic match of the model's path against known families.
    Registry,
    /// Chosen by a `lightbulb-probe` run and saved in a sidecar.
    Probe,
    /// No template found. The caller falls back to the legacy join and logs.
    None,
}

/// The per-request template variables a client may set, as `chat_template_kwargs` (the vLLM name).
///
/// A variable left `None` is UNDEFINED in the template, so the template's own default applies. Any other key is
/// refused rather than dropped: a client that asked for something should not be told it got it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateKwargs {
    /// The template's `enable_thinking` variable.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// The template's `preserve_thinking` variable.
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
}

/// A chat template and how it was found.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    /// The Jinja template text.
    pub source: String,
    /// The tier that produced it.
    pub resolved_by: Resolution,
}

impl ChatTemplate {
    /// Whether this is a template worth prompting a model with.
    ///
    /// Two ways to fail, and both mean "fall back to the legacy join":
    /// `Resolution::None` is no template at all, and a blank source is a
    /// template that renders to an empty prompt — which reaches the model as a
    /// request to continue nothing. See `non_blank`, which is where every tier
    /// enforces the second rule before it can get this far.
    ///
    /// A named predicate rather than an inline `&&` in `resolve_for_serving` so
    /// that the rule can be asserted against a hand-built `ChatTemplate`. The
    /// blank half is otherwise unreachable from a test — every tier rejects a
    /// blank before returning one — and an unreachable guard whose deletion no
    /// test notices is not a guard.
    pub fn is_usable(&self) -> bool {
        self.resolved_by != Resolution::None && !self.source.trim().is_empty()
    }

    /// Whether this template's own Jinja source branches on a `tools`
    /// variable, i.e. it is one of the checkpoint's own templates that HF's
    /// `apply_chat_template(tools=...)` convention was written for.
    ///
    /// A substring check, not a parse: real templates spell the check as
    /// `{% if tools %}`, `{%- if tools is not none %}` and similar, and there
    /// is no cheaper way to ask "does this template know what to do with a
    /// tools list" without actually rendering it with one. False positives
    /// (a template that merely mentions the word without a real branch) are
    /// possible but unseen in this codebase's Hub sample and cost nothing
    /// today, since the only caller that binds `tools` (`render_with_tools`)
    /// is the native-template arm of `api::openai::chat::tool_prompt_strategy` — this
    /// predicate exists only to keep Lightbulb's own injected-prompt fallback
    /// from being the only path in the code, per the portfolio PM's
    /// tool-calls-design-pivot ruling, condition 2: a real deployment on a
    /// tool-capable checkpoint should prefer the checkpoint's own convention
    /// once that branch is implemented, rather than talking over it with a
    /// redundant system message.
    pub fn supports_native_tools(&self) -> bool {
        self.source.contains("tools")
    }

    /// Whether this is the `poolside_v1` convention (the Laguna templates): reasoning in `<think>`, tool calls
    /// as `<arg_key>`/`<arg_value>` pairs, turns in `<assistant>`. The last tells it from GLM's templates, which
    /// share the other two.
    pub fn is_poolside_v1(&self) -> bool {
        ["<assistant>", "</think>", "<arg_key>"]
            .iter()
            .all(|tag| self.source.contains(tag))
    }

    /// Render `messages` into a prompt string.
    ///
    /// Errors rather than panicking: a template that fails to render must fall
    /// through to the next tier, not fail the request.
    ///
    /// A fresh `Environment` is built and the source re-parsed on **every**
    /// call. That is deliberate, and it was measured rather than assumed.
    ///
    /// Measured 2026-08-08, `--release`, N=20000 after a 200-iteration warmup,
    /// on Llama-3.1-8B-Instruct's real template (4723 bytes — the largest of
    /// the nine Hub templates checked), two messages:
    ///
    ///   this code (fresh `Environment` + parse per call)   235.2 us/call
    ///   `Environment` + parsed template reused              16.8 us/call
    ///   difference                                         218.4 us/call
    ///
    /// 218 us is under a quarter of ONE forward pass, and `render` is called
    /// once per request (or per contract retry), never per token — a request
    /// that emits a hundred tokens spends three orders of magnitude more time
    /// in the model than the whole prompt build costs. Caching would buy that
    /// 218 us in exchange for either an owned-template registry keyed by
    /// source, or a self-referential struct to escape `Environment<'source>`
    /// borrowing `&self.source`.
    ///
    /// Not worth it. Do not re-open this without a measurement that shows the
    /// call rate changed — e.g. `render` moving onto a per-token path, which
    /// would be a design error for other reasons.
    pub fn render(
        &self,
        messages: &[RawMessage],
        bos_token: &str,
        eos_token: &str,
    ) -> anyhow::Result<String> {
        self.render_with_tools(messages, None, bos_token, eos_token)
    }

    /// [`render`](Self::render) with the OpenAI/HF-shaped `tools` list bound as the template's `tools` variable
    /// (`[{"type": "function", "function": {name, description, parameters}}]`, what `transformers`' own
    /// `apply_chat_template(tools=...)` takes). `None` leaves `tools` UNDEFINED, not none: the context is then
    /// exactly what `render` always built, so a request without tools renders byte-for-byte as before.
    pub fn render_with_tools(
        &self,
        messages: &[RawMessage],
        tools: Option<&[serde_json::Value]>,
        bos_token: &str,
        eos_token: &str,
    ) -> anyhow::Result<String> {
        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();
        self.render_json_with_tools(&msgs, tools, bos_token, eos_token)
    }

    /// [`render_with_tools`](Self::render_with_tools) over messages already in the HF shape, so a message can
    /// carry more than `role` and `content`: an assistant's `tool_calls`, a tool result's `tool_call_id` and
    /// `name`, which the checkpoint's own template reads when it renders a conversation that already used tools.
    pub fn render_json_with_tools(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        bos_token: &str,
        eos_token: &str,
    ) -> anyhow::Result<String> {
        self.render_json_with_kwargs(
            messages,
            tools,
            bos_token,
            eos_token,
            TemplateKwargs::default(),
        )
    }

    /// [`render_json_with_tools`](Self::render_json_with_tools) with the client's [`TemplateKwargs`] bound.
    pub fn render_json_with_kwargs(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        bos_token: &str,
        eos_token: &str,
        kwargs: TemplateKwargs,
    ) -> anyhow::Result<String> {
        let mut env = minijinja::Environment::new();

        // Match the Jinja2 dialect these templates were authored against.
        // `transformers` compiles every chat template with
        // `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)`
        // (transformers/utils/chat_template_utils.py), and minijinja's defaults
        // are plain Jinja2's — both `false`. Leaving them false silently shifts
        // whitespace in any checkpoint-supplied template, which is the one
        // failure this module cannot detect: it renders, so nothing falls
        // through to the next tier and nothing is logged.
        //
        // `keep_trailing_newline` is deliberately NOT set: transformers leaves
        // it at Jinja2's default `false` too. A template author who wants a
        // trailing newline must put it inside a variable tag — `{{ '<|x|>\n' }}`
        // — as TinyLlama's real template does, because a newline in trailing
        // source position is stripped by both engines.
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );

        // Jinja2's values are Python objects, so a template author gets
        // `str.startswith`, `str.strip('\n')`, `str.split(...)` and
        // `dict.items()` without asking. minijinja's are not, and it reports
        // `unknown method: string has no method named startswith`.
        //
        // This is not hypothetical. Of the nine real Hub `chat_template`
        // values checked, two fail without this callback:
        //   Qwen3-8B                   `.startswith`/`.endswith` at chat:20,
        //                              then `.split`/`.strip('\n')`/`.lstrip`/
        //                              `.rstrip` in its `<think>` handling
        //   Mistral-7B-Instruct-v0.3   `tool.items()`, in the branch a
        //                              no-tools message list never reaches
        //
        // The Mistral case is why this is registered rather than patched per
        // template: the gap is latent until someone passes `tools`, at which
        // point it becomes a render failure on a template that has "always
        // worked".
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

        // `transformers` replaces Jinja's `tojson` with plain `json.dumps`; see `tojson`.
        env.add_filter("tojson", tojson);

        // Templates call this to reject unsupported message orders. Without it
        // minijinja reports "unknown function", which reads like our bug.
        env.add_function("raise_exception", |msg: String| {
            Err::<(), _>(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        });

        // Llama-3.x templates open with
        // `{%- set date_string = strftime_now("%d %b %Y") %}` and interpolate it
        // into the system message. This is a *global*, not a minijinja feature —
        // no feature list makes it appear, so an unregistered `strftime_now`
        // turns every Llama-3.x `tokenizer_config.json` into a tier-1 parse
        // failure that falls through to a registry guess.
        //
        // `Local`, not `Utc`: transformers calls
        // `datetime.now().strftime(fmt)`, which is local time.
        //
        // `render` is called fresh on EVERY request (see this method's own doc
        // comment: a new `Environment` is built and the source re-parsed every
        // call, and there is no cached prompt/token sequence anywhere in this
        // crate). A bare `Local::now()` here therefore made the rendered prompt
        // text — and therefore its tokenization — drift on every single call,
        // which silently defeats any content-addressed prefix match keyed on
        // tokens (`model_fuel::policies::BlockPrefixIndex`) for what is
        // semantically the identical conversation. `cached_strftime_now` bounds
        // that drift to at most once per LOCAL calendar day, which is the
        // bug's actual granularity (`strftime_now` is only ever called with a
        // date-only format in practice) — the one case this cannot remove is a
        // request that straddles local midnight, irreducible without
        // per-session prompt caching this crate does not have.
        env.add_function("strftime_now", |fmt: String| {
            cached_strftime_now(&fmt, chrono::Local::now())
                .map_err(|msg| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
        });

        let source = generation_tags_as_with(&self.source);
        env.add_template("chat", &source)?;
        let tmpl = env.get_template("chat")?;

        let msgs: minijinja::Value = messages.iter().map(template_value).collect();

        // `bos_token` goes into the prompt TEXT. Anything that tokenizes the
        // result must therefore pass `add_special_tokens = false`, or a
        // tokenizer with a `TemplateProcessing` post_processor prepends BOS a
        // second time. See the module docs; the flag is carried by
        // `openai/chat.rs`'s `BuiltPrompt`.
        let base = minijinja::context! {
            messages => msgs,
            bos_token => bos_token,
            eos_token => eos_token,
            add_generation_prompt => true,
            enable_thinking => optional_bool(kwargs.enable_thinking),
            preserve_thinking => optional_bool(kwargs.preserve_thinking),
        };
        let out = match tools {
            Some(t) => tmpl.render(minijinja::context! {
                tools => t.iter().map(template_value).collect::<minijinja::Value>(),
                ..base
            })?,
            None => tmpl.render(base)?,
        };
        Ok(out)
    }
}

fn optional_bool(v: Option<bool>) -> minijinja::Value {
    v.map_or(minijinja::Value::UNDEFINED, minijinja::Value::from)
}

/// File name of a template sidecar; see [`sidecar_path`] for where it lives.
pub const SIDECAR_NAME: &str = "lightbulb-chat-template.json";

/// A template pinned to a checkpoint on disk, with the reasoning that produced
/// it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sidecar {
    /// The Jinja template text.
    pub template: String,
    /// How the template was originally chosen.
    pub resolved_by: Resolution,
    /// What justified the choice, in prose. Load-bearing: without it a guess
    /// and a measurement look the same on disk.
    pub evidence: String,
    /// When it was chosen; `lightbulb-probe` writes RFC 3339 UTC.
    pub resolved_at: String,
    /// Fingerprint of the checkpoint the template belongs to. A sidecar whose value does not match is ignored.
    pub model_fingerprint: String,
}

fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    // Truncated to 8 bytes. This identifies a checkpoint; it is not defending
    // against an adversary who gets to pick the file contents.
    hex::encode(&Sha256::digest(bytes)[..8])
}

/// Fingerprint of the checkpoint at `model_path`, or `None` when one cannot be
/// computed.
///
/// **`None` is the point of the return type.** This previously read
/// `config.json` through `unwrap_or_default()`, so every path without a
/// readable one hashed to the same constant — two unrelated empty directories
/// and every `.gguf` file path all produced `bd60acb658c79e45`. A sidecar
/// carrying that constant then matched any such checkpoint and was served at
/// `Resolution::Sidecar`, the highest-authority tier, with `evidence` claiming
/// it had been measured on that model. `ModelRunner::start` accepts "either a
/// directory … or a `.gguf` file", so that path was reachable. A fingerprint
/// that cannot be computed must never compare equal to a stored one, which is
/// exactly what no value at all guarantees.
///
/// SHA-256 rather than `DefaultHasher`: the latter is explicitly unstable
/// across Rust releases, so a toolchain upgrade silently invalidates every
/// sidecar on disk. `sha2` is already a direct dependency, so that was a cost
/// paid for nothing.
pub fn fingerprint(model_path: &Path) -> Option<String> {
    // A single-file checkpoint (`.gguf`) has no `config.json` to hash, so the
    // file itself is the checkpoint: size + mtime + file name.
    //
    // Deliberately NOT the contents. A quantized 7B is several gigabytes and
    // this runs on the first resolve for the model. The three fields together
    // separate the cases that actually occur — a different model at the same
    // path, a different quant of the same model, a re-download — because each
    // changes the length or the mtime. They will not notice an in-place edit
    // that preserves both, which no checkpoint swap does.
    //
    // File NAME, not full path: the sidecar lives beside the file and travels
    // with it, so keying on the full path would invalidate every sidecar when
    // a checkpoint tree is moved, and buy no safety in return.
    if model_path.is_file() {
        let md = std::fs::metadata(model_path).ok()?;
        let mtime = md
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        let name = model_path.file_name()?.to_string_lossy().into_owned();
        return Some(digest(
            format!("gguf:{name}:{}:{}", md.len(), mtime.as_nanos()).as_bytes(),
        ));
    }
    Some(digest(&std::fs::read(model_path.join("config.json")).ok()?))
}

/// What a `.gguf` file declares about its own chat template and special tokens.
///
/// `None` from [`read_gguf_declaration`] means "not a GGUF, or unreadable as
/// one". A `Some` whose fields are all `None` means "a valid GGUF that declares
/// nothing" — a different fact, and the callers need to tell them apart.
pub(crate) struct GgufDeclaration {
    pub template: Option<String>,
    pub bos: Option<String>,
    pub eos: Option<String>,
}

/// Read the declaration out of a `.gguf` header.
///
/// Uses Fuel's `MmapedContent`, not our `src/gguf/` and not MLMF. `fuel-core` is
/// an unconditional dependency and `fuel-engine` enables none, so this works in
/// the default build; `src/gguf/` is candlelight-era and slated for retirement
/// with the three `src/model/custom_*` files that take `crate::gguf::Content`.
/// The read is behind this one function so the reader can be swapped later
/// without touching resolution.
///
/// **Cost, stated accurately.** Mapping is virtual, but `Content::read`
/// materialises the *entire* metadata block eagerly — on the real TinyLlama
/// Q4_0 that is `tokenizer.ggml.tokens` as 32 000 heap `String`s, plus the
/// parallel score and token-type arrays. And this runs **twice per start**, not
/// once: `resolve_for_model` calls `resolve` and `special_tokens`, and each
/// calls this. Not per request, and not a correctness problem — but if startup
/// latency ever matters, memoise here rather than re-deriving why it is slow.
fn read_gguf_declaration(model_path: &Path) -> Option<GgufDeclaration> {
    if !model_path.is_file()
        || !model_path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return None;
    }

    let mc = match fuel::quantized::gguf_mmap::MmapedContent::from_path(model_path) {
        Ok(mc) => mc,
        Err(e) => {
            // Do NOT say "this is not a valid GGUF" — measured 2026-08-15, that
            // is often a false statement about the operator's file. Fuel's
            // `Content::read` parses the metadata block FIRST and in full, then
            // walks the tensor directory and calls `GgmlDType::from_u32`
            // (`fuel-formats/src/gguf.rs:432-433`), whose table at our pinned rev
            // `8771997e` (`fuel-ir/src/quantized.rs:35`) accepts only
            // {0,1,2,3,6..=15,30} — 15 codes. Every IQ code is absent: IQ4_NL
            // (20), IQ3_S (21), IQ4_XS (23) among them, all ordinary
            // quantizations llama.cpp reads happily. On such a file the chat
            // template is decoded, sits in memory, and is discarded because of
            // a tensor we never needed.
            //
            // We COULD avoid this. fuel-core re-exports the primitives —
            // `VersionedMagic::read`, `read_string`, `ValueType::from_u32`,
            // `Value::read` are all pub (`gguf_file.rs:19-21`) — so a
            // metadata-only reader that stops before the tensor directory is
            // ~25 lines at the current pin. We CHOSE not to own a hand-rolled
            // parser for a case our checkpoints do not hit. Recorded as a
            // decision so the next person does not re-derive it as an
            // impossibility. What is missing upstream is a convenience
            // function, not a capability.
            //
            // Do NOT say "not a valid GGUF" — for an IQ file that is a false
            // statement about the operator's file, and the fall-through lands
            // on a family guess with no end-of-turn marker, which is the exact
            // defect this epic fixes. Do NOT say "does not YET decode" either:
            // codes 4 and 5 (Q4_2, Q4_3) are also rejected and are *retired*,
            // not future — ggml has eight retired codes. "Not yet" sends an
            // operator with an old file looking forward when they should look
            // back. Name the symptom, not a guess at the era.
            //
            // Counting note: the 20-omitted figure is 35 live codes minus these
            // 15, per MLMF's cross-check against llama.cpp's own static_asserts
            // (27 of 27 block sizes, zero mismatches). Retired codes are NOT in
            // that 35, so they are additional to the 20 rather than part of it —
            // an earlier draft said "omits 20 ... and retired ones", which was
            // arithmetically incoherent.
            tracing::warn!(
                "{}: Fuel could not open this GGUF ({e}); falling through to the \
                 file-based tiers. If the file is otherwise sound, the likely cause \
                 is a tensor quantization outside Fuel's ggml type table, which \
                 covers 15 codes and omits 20 of the 35 currently in use (the IQ* \
                 and TQ* families) as well as retired ones such as Q4_2 and Q4_3. \
                 The chat template may be present and readable but is unreachable \
                 until that table covers this file.",
                model_path.display()
            );
            return None;
        }
    };
    let md = mc.metadata();

    // `to_string()` here returns `Result<&String>` — it is Fuel's accessor, not
    // `Display::to_string`. Cloning is deliberate: the mmap is dropped with `mc`.
    //
    // The `match` is NOT decoration. Written as
    // `.and_then(|v| v.to_string().ok())`, a template that is PRESENT but not a
    // string (an array, an integer) collapses into the same `None` as a template
    // that is ABSENT — identical in the return type AND in the log, since only
    // `resolve`'s one `debug!` would fire. A GGUF declaring its template as an
    // array would then emit "no usable chat template" and fall to a family guess
    // with no end-of-turn marker: this epic's own failure mode, inside its fix.
    // Absent is benign and common; present-but-undecodable is a malformed file
    // and must say so.
    let template = match md.get("tokenizer.chat_template") {
        None => None,
        Some(v) => match v.to_string() {
            Ok(s) => non_blank(
                s.clone(),
                &format!("{} (GGUF metadata)", model_path.display()),
            ),
            Err(e) => {
                tracing::warn!(
                    "{}: GGUF tokenizer.chat_template is present but not a string \
                     ({e}); treating the file as declaring no template. This is a \
                     malformed checkpoint, not a normal one.",
                    model_path.display()
                );
                None
            }
        },
    };

    // ⚠️ A GGUF MAY CARRY SEVERAL TEMPLATES AND THIS READER TAKES ONE.
    //
    // `tokenizer.chat_template` is the unnamed default. A checkpoint may ALSO
    // ship `tokenizer.chat_template.<name>` entries and a
    // `tokenizer.chat_templates` array naming them. Measured on
    // `ggml-vocab-command-r.gguf`, the one file in the local 30-file corpus that
    // does this:
    //
    //   tokenizer.chat_template            1204 bytes   the default, UNNAMED
    //   tokenizer.chat_template.rag        3695 bytes
    //   tokenizer.chat_template.tool_use   3911 bytes
    //   tokenizer.chat_templates           ["tool_use", "rag"]   NAMES, not bodies
    //
    // Note the default is NOT in the names array, so enumerating from that array
    // alone misses it, and reading only the unnamed key misses the other two.
    // Trusting either side is lossy in a different direction, which is why both
    // are read and disagreements are reported rather than reconciled.
    //
    // TAKING THE DEFAULT IS THE RIGHT CHOICE HERE -- serving a `rag` template to
    // an ordinary chat request would be wrong. THE DEFECT WAS THE SILENCE: this
    // returned one of three and reported no loss, so an operator whose model has
    // a tool-use template had no way to learn it was never considered.
    {
        let present: std::collections::BTreeSet<&str> = md
            .keys()
            .filter_map(|k| k.strip_prefix("tokenizer.chat_template."))
            .collect();
        let declared: std::collections::BTreeSet<&str> = match md.get("tokenizer.chat_templates") {
            Some(fuel::quantized::gguf_file::Value::Array(names)) => names
                .iter()
                .filter_map(|n| n.to_string().ok())
                .map(String::as_str)
                .collect(),
            _ => Default::default(),
        };
        if !present.is_empty() || !declared.is_empty() {
            let named_but_absent: Vec<&str> = declared.difference(&present).copied().collect();
            let present_but_unnamed: Vec<&str> = present.difference(&declared).copied().collect();
            tracing::warn!(
                "{}: this GGUF declares {} NAMED chat template(s) ({:?}) in addition to the \
                 unnamed default, and only the default is used. Named templates are not \
                 selectable here, so any behaviour they encode is unavailable. \
                 named-but-absent: {:?}; present-but-unnamed: {:?}.",
                model_path.display(),
                present.len(),
                present,
                named_but_absent,
                present_but_unnamed
            );
        }
    }

    // Byte-exact: the token is rendered into prompt TEXT and the tokenizer must
    // recognise the identical bytes. Never trim or normalize here.
    //
    // Present-but-wrong-type must not collapse into the same `None` as
    // absent, and must not pass silently — same rule as
    // `tokenizer.chat_template` above, applied to the vocabulary array. A
    // checkpoint whose `tokenizer.ggml.tokens` is present but not an array is
    // malformed, not merely lacking a vocabulary, and the operator needs to
    // know which. `tokens_wrong_type` records that this warn already fired,
    // so `lookup` below does not also claim the key is "absent" for a key
    // that is present but broken.
    let mut tokens_wrong_type = false;
    let tokens = match md.get("tokenizer.ggml.tokens") {
        None => None,
        Some(v) => match v.to_vec() {
            Ok(arr) => Some(arr),
            Err(e) => {
                tracing::warn!(
                    "{}: GGUF tokenizer.ggml.tokens is present but not an array ({e}); \
                     BOS/EOS token ids cannot be resolved to text.",
                    model_path.display()
                );
                tokens_wrong_type = true;
                None
            }
        },
    };
    let lookup = |key: &str| -> Option<String> {
        // `to_u64()`, NOT `to_u32()`. Fuel's `to_u32` accepts ONLY the `U32`
        // tag (`fuel-formats/src/gguf.rs:227`) and errors on `I32`/`U64`/`U16`,
        // while `to_u64` (`:242`) upcasts from U8/U16/U32/U64/Bool. That
        // NARROWS the class of unreadable integer types rather than removing
        // it — measured against the pinned rev, `to_u64` still bails on
        // `I8`/`I16`/`I32`/`I64` (and on `F32`/`F64`/`String`/`Array`), so an
        // `INT32`-typed id still fails to read. The `Err` arm below is that
        // residue: with `to_u32().ok()?` OR `to_u64().ok()?` alone, a token id
        // stored as an unreadable type yields `None` with NO log,
        // `out.bos`/`out.eos` stay empty, and `special_tokens`' tier-3 warning
        // then tells the operator the checkpoint "declares no BOS or EOS
        // token" — which is false. It declared one; we failed to read its
        // type. Our fixture is safe (both ids verified as tag 4 on the real
        // file), but the residue must warn rather than disappear.
        let raw = md.get(key)?;
        let id = match raw.to_u64() {
            Ok(n) => match usize::try_from(n) {
                Ok(i) => i,
                Err(_) => {
                    // The ONLY remaining silent path in this function, and it
                    // was the wrong one to leave silent: an id too large to
                    // index is a checkpoint that is actively WRONG, not one
                    // that is merely missing something. Falling through with
                    // `?` made it indistinguishable from an absent key — in
                    // the function whose entire job is telling those apart.
                    tracing::warn!(
                        "{}: GGUF {key} is {n}, which is too large to index                          tokenizer.ggml.tokens on this platform; leaving that                          token empty. The checkpoint is malformed, not silent.",
                        model_path.display()
                    );
                    return None;
                }
            },
            Err(e) => {
                tracing::warn!(
                    "{}: GGUF {key} is present but not an integer type `to_u64` can read \
                     ({e}); leaving that token empty.",
                    model_path.display()
                );
                return None;
            }
        };
        let toks = match tokens {
            Some(t) => t,
            None => {
                // Do not also claim "absent" for a key that is present but
                // the wrong type — that warn already fired above.
                if !tokens_wrong_type {
                    tracing::warn!(
                        "{}: GGUF {key} is {id}, but tokenizer.ggml.tokens is absent, so it \
                         cannot be resolved to text; leaving that token empty.",
                        model_path.display()
                    );
                }
                return None;
            }
        };
        // Out of range and present-but-not-a-string are different facts about
        // the file and must not collapse into one `None`: a `toks.get(id)`
        // miss is a bad id, a `to_string()` error is a bad vocabulary entry.
        // Asserting one unconditionally when either could have happened would
        // be self-contradictory on the other's fixture.
        match toks.get(id) {
            Some(t) => match t.to_string() {
                Ok(s) => Some(s.clone()),
                Err(e) => {
                    tracing::warn!(
                        "{}: GGUF {key} is {id}, but tokenizer.ggml.tokens[{id}] is not a \
                         string ({e}); leaving that token empty.",
                        model_path.display()
                    );
                    None
                }
            },
            None => {
                tracing::warn!(
                    "{}: GGUF {key} is {id}, which is out of range for tokenizer.ggml.tokens \
                     ({} entries); leaving that token empty.",
                    model_path.display(),
                    toks.len()
                );
                None
            }
        }
    };

    Some(GgufDeclaration {
        template,
        bos: lookup("tokenizer.ggml.bos_token_id"),
        eos: lookup("tokenizer.ggml.eos_token_id"),
    })
}

/// Where a checkpoint's companion JSON (`tokenizer_config.json`,
/// `config.json`, `tokenizer.json`) lives.
///
/// A directory checkpoint holds them inside. A single-file `.gguf` checkpoint
/// holds them **beside** the file, because a file has no inside — the same rule
/// `sidecar_path` applies, and for the same reason: `ModelRunner::start`
/// accepts either path.
///
/// Without this, `special_tokens` read `foo.gguf/tokenizer_config.json` and
/// `foo.gguf/config.json`, which cannot exist, so every GGUF checkpoint
/// resolved to `bos: "", eos: ""` on every request and the warning told the
/// operator to add a file the code would never have looked for. `fingerprint`
/// and `sidecar_path` already branched on `is_file`; this is the third.
///
/// Falls back to `model_path` itself when the file has no parent — a bare
/// relative `"foo.gguf"` yields `Some("")`, which is the current directory and
/// is what we want, so only a genuinely parentless path (a root) lands here.
fn metadata_dir(model_path: &Path) -> &Path {
    if model_path.is_file() {
        model_path.parent().unwrap_or(model_path)
    } else {
        model_path
    }
}

/// Where the sidecar for `model_path` lives.
///
/// A directory checkpoint holds it inside. A single-file `.gguf` checkpoint
/// holds it beside the file, because a file has no inside — and both are paths
/// `ModelRunner::start` accepts, so an operator running the probe against
/// either has to find the answer where the model is.
///
/// Not `metadata_dir` + a fixed name: the sidecar is named AFTER the checkpoint
/// (`foo.gguf.lightbulb-chat-template.json`), so that two `.gguf` files in one
/// directory get two sidecars instead of fighting over one.
pub fn sidecar_path(model_path: &Path) -> std::path::PathBuf {
    if model_path.is_file() {
        let mut name = model_path.as_os_str().to_os_string();
        name.push(".");
        name.push(SIDECAR_NAME);
        std::path::PathBuf::from(name)
    } else {
        model_path.join(SIDECAR_NAME)
    }
}

/// Write `sc` as pretty-printed JSON to [`sidecar_path`], replacing any sidecar already there.
pub fn write_sidecar(model_path: &Path, sc: &Sidecar) -> anyhow::Result<()> {
    let json = serde_json::to_string_pretty(sc)?;
    std::fs::write(sidecar_path(model_path), json)?;
    Ok(())
}

/// Read the sidecar, rejecting one that cannot be shown to belong to this
/// checkpoint or that carries no usable template.
///
/// The fingerprint comparison is the whole point of the function. A model
/// directory that gets re-pointed at another checkpoint — a common enough thing
/// to do with a symlink or a re-download — would otherwise inherit the previous
/// model's template at the highest-authority tier, with a `resolved_by: Probe`
/// on it claiming it was measured.
///
/// A blank `template` is rejected for a related reason. It is the "corrupted
/// sidecar" case — hand-edited or truncated — and this is the tier read BEFORE
/// the checkpoint's own `tokenizer_config.json`, so accepting one would serve
/// an empty prompt in preference to a real template sitting on disk. See
/// `non_blank`.
///
/// Every rejection is logged, because the observable consequence of one is that
/// the server quietly falls to a registry guess. The single silent path is a
/// sidecar that is simply not there, which is the ordinary case for every
/// checkpoint that has never been probed.
pub fn read_sidecar(model_path: &Path) -> Option<Sidecar> {
    let path = sidecar_path(model_path);
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!("ignoring {}: cannot be read: {e}", path.display());
            return None;
        }
    };
    let mut sc: Sidecar = match serde_json::from_str(&raw) {
        Ok(sc) => sc,
        Err(e) => {
            tracing::warn!(
                "ignoring {}: not a valid {SIDECAR_NAME} document: {e}",
                path.display()
            );
            return None;
        }
    };
    // Before the fingerprint check, because this is a property of the document
    // rather than of its relationship to the checkpoint: a hand-edited or
    // truncated sidecar whose `template` is blank is malformed no matter which
    // model it was written for. See `non_blank` for why blank is unusable, and
    // note that this is the tier the probe writes to — the highest-authority
    // one — so a blank here would outrank the checkpoint's own
    // `tokenizer_config.json` on every subsequent start.
    sc.template = non_blank(sc.template, &path.display().to_string())?;
    let Some(actual) = fingerprint(model_path) else {
        tracing::warn!(
            "ignoring {}: no fingerprint can be computed for {} (a directory checkpoint needs a \
             readable config.json), so the sidecar cannot be shown to belong to this checkpoint",
            path.display(),
            model_path.display()
        );
        return None;
    };
    if sc.model_fingerprint != actual {
        tracing::warn!(
            "ignoring {}: fingerprint {} does not match checkpoint {}",
            path.display(),
            sc.model_fingerprint,
            actual
        );
        return None;
    }
    Some(sc)
}

/// Reject a template source that is blank, so the tier that read it falls
/// through instead of resolving.
///
/// **A blank template is unusable, not merely unhelpful.** It parses, it
/// renders, and it renders to nothing — so the model receives a request to
/// continue an empty prompt, which is the silent-wrong-output failure this
/// module exists to remove, in its worst form: no tier falls through, no render
/// error is raised, and the prompt does not even look wrong, because there is
/// no prompt. Falling through is strictly better than refusing at serving time,
/// because the remaining tiers may still find a real template, and a registry
/// guess for a chat model beats the legacy join.
///
/// `trim().is_empty()`, not `is_empty()`: `" "` and `"\n"` reach the model as
/// the same "continue nothing" request `""` does, and a truncated or
/// hand-edited file is far more likely to leave whitespace behind than to leave
/// exactly zero bytes.
///
/// Always logs. A checkpoint carrying a blank `chat_template` is malformed and
/// the operator has to hear about it — the tier below will resolve *something*,
/// so silence here is precisely how this defect stayed invisible.
fn non_blank(source: String, origin: &str) -> Option<String> {
    if source.trim().is_empty() {
        tracing::warn!(
            "{origin}: the chat template is blank ({} bytes, no non-whitespace content). A blank \
             template renders to an empty prompt, which reaches the model as a request to \
             continue nothing, so it is unusable; falling through to the next tier.",
            source.len()
        );
        return None;
    }
    Some(source)
}

/// Extract `chat_template` from a parsed `tokenizer_config.json`.
///
/// Two shapes are real. Most checkpoints store a string. Some store a **list**
/// of `{"name": …, "template": …}` entries — Hermes-3 ships `default` and
/// `tool_use` — which `transformers` supports, resolving to the entry named
/// `default` when the caller names no template.
///
/// Handling only the string form sent every such checkpoint to a registry
/// guess, reported as a successful tier-3 match, with nothing logged: the
/// checkpoint's own authoritative template was on disk and was skipped. The
/// list form costs ten lines, so it is handled rather than merely warned about.
/// Everything this still cannot use is logged, because the alternative is an
/// operator seeing a family guess for a model that ships a template.
fn chat_template_field(v: &serde_json::Value) -> Option<String> {
    let ct = v.get("chat_template")?;
    if let Some(s) = ct.as_str() {
        return non_blank(s.to_string(), "tokenizer_config.json");
    }
    if let Some(entries) = ct.as_array() {
        for e in entries {
            if e.get("name").and_then(serde_json::Value::as_str) != Some("default") {
                continue;
            }
            if let Some(t) = e.get("template").and_then(serde_json::Value::as_str) {
                // Returns whatever `non_blank` decides rather than continuing
                // the loop: the `default` entry was found, so the "none of
                // these is a default" warning below would be a false report.
                return non_blank(
                    t.to_string(),
                    "tokenizer_config.json's \"default\" chat_template entry",
                );
            }
        }
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
            .collect();
        tracing::warn!(
            "tokenizer_config.json lists chat_template entries {names:?}, none of which is a \
             \"default\" with a string template; falling through to the next tier"
        );
        return None;
    }
    tracing::warn!(
        "tokenizer_config.json has a chat_template that is neither a string nor a list of named \
         templates; falling through to the next tier"
    );
    None
}

/// Resolve a template, cheapest tier first. Stops at the first hit.
///
/// Tier 4 (the probe) is deliberately absent: it costs generations and its
/// conclusion gets persisted, so it is an operator action. See spec §4.
pub fn resolve(model_dir: &Path) -> ChatTemplate {
    // Tier 0 — sidecar.
    if let Some(sc) = read_sidecar(model_dir) {
        tracing::info!("chat template: sidecar, recorded as {:?}", sc.resolved_by);
        return ChatTemplate {
            source: sc.template,
            // The sidecar's OWN `resolved_by`, not `Resolution::Sidecar`.
            // Spec §1 gives tier 0 the confidence "whatever produced it —
            // recorded"; flattening every sidecar to `Sidecar` erases the one
            // distinction the file exists to carry, between a probe's
            // measurement and a hand-written guess. `Sidecar` is still the
            // right answer when that is literally what the file records.
            resolved_by: sc.resolved_by,
        };
    }

    // Tiers 1 and 2 read companion JSON, which for a `.gguf` checkpoint sits
    // beside the file rather than inside it. Tier 3 deliberately keeps the
    // ORIGINAL path: `from_family` matches path components leaf-first, and for
    // a single-file checkpoint the file name is the component carrying the
    // model's name.
    let meta = metadata_dir(model_dir);

    // Tier 1, GGUF branch — checked BEFORE `tokenizer_config.json`.
    //
    // A `.gguf` is file-scoped; a companion JSON is directory-scoped. Two
    // `.gguf` files can share a directory — which is why sidecars are named
    // after the checkpoint rather than sharing one — so a single
    // `tokenizer_config.json` beside them cannot be authoritative for both. The
    // in-file metadata is unambiguously about THESE weights. Spec §3.
    if let Some(d) = read_gguf_declaration(model_dir) {
        if let Some(t) = d.template {
            tracing::info!("chat template: GGUF metadata");
            return ChatTemplate {
                source: t,
                resolved_by: Resolution::GgufMetadata,
            };
        }
        tracing::debug!(
            "{}: valid GGUF, no usable tokenizer.chat_template; falling through.",
            model_dir.display()
        );
    }

    // Tier 1 — the authoritative source, when the checkpoint ships one.
    if let Ok(raw) = std::fs::read_to_string(meta.join("tokenizer_config.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(t) = chat_template_field(&v) {
                tracing::info!("chat template: tokenizer_config.json");
                return ChatTemplate {
                    source: t,
                    resolved_by: Resolution::TokenizerConfig,
                };
            }
        }
    }

    // Tier 2 — vocabulary signature. Only fires when markers are *added
    // tokens*; TinyLlama's `<|user|>` is ordinary text, so this misses it.
    if let Some(t) = registry::from_vocab_signature(meta) {
        tracing::info!("chat template: vocabulary signature");
        return ChatTemplate {
            source: t,
            resolved_by: Resolution::VocabSignature,
        };
    }

    // Tier 3 — family registry. Heuristic; §3's monitor exists for when it is
    // wrong.
    if let Some(t) = registry::from_family(model_dir) {
        tracing::info!("chat template: family registry (heuristic)");
        return ChatTemplate {
            source: t,
            resolved_by: Resolution::Registry,
        };
    }

    tracing::warn!(
        "no chat template resolved for {}; falling back to the legacy role: content join. \
         Run `lightbulb-probe {}` to determine one.",
        model_dir.display(),
        model_dir.display()
    );
    ChatTemplate {
        source: String::new(),
        resolved_by: Resolution::None,
    }
}

// ─── Special tokens ─────────────────────────────────────────────────────────
//
// `render` takes `bos_token` and `eos_token` because real templates reference
// them as bare variables. They must come FROM THE CHECKPOINT.
//
// Passing a hardcoded `"<s>"` / `"</s>"` is correct for exactly the Llama-2
// family and silently wrong everywhere else: Llama-3 uses `<|begin_of_text|>`
// and `<|eot_id|>`, Qwen/ChatML uses `<|endoftext|>` and `<|im_end|>`. A
// template rendered with another model's special tokens still renders — so it
// does not fall through to the next tier, nothing is logged, and the model is
// prompted with text it has never seen in training. That is the same
// silent-wrong-output failure this whole module exists to remove, and it is
// worse than the one it replaced because the prompt now LOOKS right.

/// The special tokens a chat template is rendered with, read from the
/// checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    /// Beginning-of-sequence token text.
    pub bos: String,
    /// End-of-sequence token text.
    pub eos: String,
}

/// Read one `*_token` field out of a parsed `tokenizer_config.json`.
///
/// Two shapes are real and both appear on the Hub. Most checkpoints store a
/// bare string (`"eos_token": "<|eot_id|>"`). Checkpoints saved by an older
/// `transformers` store the serialised `AddedToken` object
/// (`"eos_token": {"content": "</s>", "lstrip": false, "normalized": false, …}`)
/// — TinyLlama's own Hub `tokenizer_config.json` is of that second kind.
/// Handling only the string form would send half the Hub to the id fallback
/// below with nothing logged.
fn token_field(v: &serde_json::Value, key: &str) -> Option<String> {
    let t = v.get(key)?;
    if let Some(s) = t.as_str() {
        return Some(s.to_string());
    }
    t.get("content")?.as_str().map(str::to_string)
}

/// `config.json`'s `bos_token_id` / `eos_token_id`.
///
/// The value is usually an integer but may be a **list**: Llama-3.1-Instruct
/// ships `"eos_token_id": [128001, 128008, 128009]`, the set of ids that end
/// generation. Nothing in that list says which one a template should append
/// after a message, so a list is a guess and is logged as one. The first entry
/// is taken because it is deterministic and no ordering there is meaningful —
/// and this path is only reached by a checkpoint that ships **no**
/// `tokenizer_config.json`, which no multi-EOS model does, since such a model
/// needs one for its own template.
fn token_id(cfg: &serde_json::Value, key: &str) -> Option<u64> {
    let v = cfg.get(key)?;
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    let arr = v.as_array()?;
    if arr.len() > 1 {
        tracing::warn!(
            "config.json {key} is a list {v}; using the first entry. Ship a \
             tokenizer_config.json with an explicit {} to remove the guess.",
            key.trim_end_matches("_id")
        );
    }
    arr.first()?.as_u64()
}

/// Look an id up in `tokenizer.json`'s `added_tokens`.
///
/// `added_tokens` rather than the full `model.vocab`: BOS/EOS are always added
/// tokens, the array is short, and reading the whole vocab of a 150k-token
/// tokenizer to find two entries is work for nothing.
fn added_token_text(tokenizer: &serde_json::Value, id: u64) -> Option<String> {
    tokenizer
        .get("added_tokens")?
        .as_array()?
        .iter()
        .find(|t| t.get("id").and_then(serde_json::Value::as_u64) == Some(id))
        .and_then(|t| t.get("content").and_then(serde_json::Value::as_str))
        .map(str::to_string)
}

/// Resolve the checkpoint's BOS and EOS token text.
///
/// Sources, in order:
///
/// 1. `tokenizer_config.json`'s `bos_token` / `eos_token` — authoritative, and
///    the same field `transformers` reads.
/// 2. `config.json`'s `bos_token_id` / `eos_token_id`, looked up in
///    `tokenizer.json`'s `added_tokens`. This is what serves the checkpoint
///    this project tests against: the TinyLlama-1.1B-Chat snapshot has no
///    `tokenizer_config.json` at all (only `config.json`, `model.safetensors`
///    and `tokenizer.json`), and its ids 1 and 2 map to `<s>` and `</s>` there.
/// 3. **Empty string, with a warning naming the checkpoint.**
///
/// Tier 3 is empty rather than `"<s>"` / `"</s>"` deliberately. A default of
/// `</s>` is a *specific model family's* token, so it would put a foreign
/// special token into the prompt of every checkpoint that declares nothing —
/// unrecoverably, because the render succeeds and no tier falls through. An
/// empty string omits the marker instead: the prompt is then merely incomplete
/// rather than actively lying, single-turn prompting (where the marker sits
/// after the user's message and before the generation prompt) is barely
/// affected, and the warning names the directory so the gap is fixable. The
/// rule is "never invent a token", and empty is the only value that obeys it.
pub fn special_tokens(model_path: &Path) -> SpecialTokens {
    let mut out = SpecialTokens::default();

    // A `.gguf` checkpoint's companion JSON is beside the file, not inside it.
    // See `metadata_dir`.
    let meta = metadata_dir(model_path);

    // Same precedence as `resolve`: a GGUF's own metadata outranks a companion
    // JSON, per spec §3. Fills each token independently — a file that declares
    // one and not the other gets the one it declares plus a resolved fallback
    // for the other, matching the existing per-token behaviour below.
    if let Some(d) = read_gguf_declaration(model_path) {
        if let Some(b) = d.bos {
            out.bos = b;
        }
        if let Some(e) = d.eos {
            out.eos = e;
        }
    }

    // Tier 1 — the checkpoint's own declaration.
    //
    // Per-token and only-if-empty, matching tier 2 below. This is NOT
    // cosmetic: these two lines were unconditional, so a GGUF whose own
    // metadata had already supplied `<s>`/`</s>` would have them overwritten
    // here — with `""` whenever the companion JSON omits the key, which is
    // usual for a JSON shipped beside a `.gguf`. An empty EOS renders a
    // template with no end-of-turn marker, which is the defect this module
    // exists to prevent.
    if let Ok(raw) = std::fs::read_to_string(meta.join("tokenizer_config.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if out.bos.is_empty() {
                out.bos = token_field(&v, "bos_token").unwrap_or_default();
            }
            if out.eos.is_empty() {
                out.eos = token_field(&v, "eos_token").unwrap_or_default();
            }
        }
    }

    // Tier 2 — ids from config.json, resolved through tokenizer.json. Applied
    // per token, not per file: a checkpoint that declares one and not the other
    // gets the one it declares plus a resolved fallback for the other.
    if out.bos.is_empty() || out.eos.is_empty() {
        let cfg = std::fs::read_to_string(meta.join("config.json"))
            .ok()
            .and_then(|r| serde_json::from_str::<serde_json::Value>(&r).ok());
        let tok = std::fs::read_to_string(meta.join("tokenizer.json"))
            .ok()
            .and_then(|r| serde_json::from_str::<serde_json::Value>(&r).ok());
        if let (Some(cfg), Some(tok)) = (cfg, tok) {
            for (slot, key) in [
                (&mut out.bos, "bos_token_id"),
                (&mut out.eos, "eos_token_id"),
            ] {
                if slot.is_empty() {
                    if let Some(text) =
                        token_id(&cfg, key).and_then(|id| added_token_text(&tok, id))
                    {
                        *slot = text;
                    }
                }
            }
        }
    }

    // Tier 3 — nothing resolved. Say so; do not invent one.
    if out.bos.is_empty() || out.eos.is_empty() {
        // Names `meta`, not `model_path`: for a `.gguf` checkpoint those differ,
        // and the operator needs the directory the files are actually read
        // from, not the path to the weights.
        //
        // "No X could be resolved," NOT "X declares no Y." A GGUF whose own
        // metadata DOES declare `bos_token_id`/`eos_token_id`, but in a type
        // or against a token list `read_gguf_declaration`'s `lookup` cannot
        // read, reaches this same empty `out.bos`/`out.eos` as a checkpoint
        // that never declared anything — and an earlier warn from that read
        // already named the real reason. "Declares no X" would be false for
        // that checkpoint: it declared one; reading it is what failed.
        tracing::warn!(
            "no {} could be resolved for {}; rendering its chat template with an empty \
             string there. A chat template that references the missing token will omit \
             it. If the checkpoint's own metadata declares one, an earlier warning names \
             why it could not be read. Otherwise, add a tokenizer_config.json with \
             bos_token/eos_token, or a config.json with bos_token_id/eos_token_id whose \
             ids appear in tokenizer.json's added_tokens.",
            match (out.bos.is_empty(), out.eos.is_empty()) {
                (true, true) => "BOS or EOS token",
                (true, false) => "BOS token",
                _ => "EOS token",
            },
            meta.display(),
        );
    }

    out
}

/// A resolved template together with the special tokens it must be rendered
/// with.
///
/// The pair travels together because separating them is how a template ends up
/// rendered with another model's tokens: both are read from the same checkpoint
/// at the same moment, and a caller holding only a `ChatTemplate` has to supply
/// `bos`/`eos` from somewhere, which in practice means a literal.
#[derive(Debug, Clone)]
pub struct ResolvedTemplate {
    /// The template.
    pub template: ChatTemplate,
    /// The special tokens of the same checkpoint.
    pub tokens: SpecialTokens,
}

impl ResolvedTemplate {
    /// Render `messages` with this checkpoint's own special tokens.
    pub fn render(&self, messages: &[RawMessage]) -> anyhow::Result<String> {
        self.template
            .render(messages, &self.tokens.bos, &self.tokens.eos)
    }

    /// [`render`](Self::render) with `tools` bound as the template's `tools` variable; see
    /// [`ChatTemplate::render_with_tools`].
    pub fn render_with_tools(
        &self,
        messages: &[RawMessage],
        tools: &[serde_json::Value],
    ) -> anyhow::Result<String> {
        self.template
            .render_with_tools(messages, Some(tools), &self.tokens.bos, &self.tokens.eos)
    }

    /// [`render_with_tools`](Self::render_with_tools) over HF-shaped message values; see
    /// [`ChatTemplate::render_json_with_tools`].
    pub fn render_json_with_tools(
        &self,
        messages: &[serde_json::Value],
        tools: &[serde_json::Value],
    ) -> anyhow::Result<String> {
        self.template.render_json_with_tools(
            messages,
            Some(tools),
            &self.tokens.bos,
            &self.tokens.eos,
        )
    }

    /// Render HF-shaped messages with this checkpoint's special tokens and the client's [`TemplateKwargs`].
    /// `tools` is `None` for a request that offers none.
    pub fn render_json_with_kwargs(
        &self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        kwargs: TemplateKwargs,
    ) -> anyhow::Result<String> {
        self.template.render_json_with_kwargs(
            messages,
            tools,
            &self.tokens.bos,
            &self.tokens.eos,
            kwargs,
        )
    }

    /// Which tier produced the template.
    pub fn resolved_by(&self) -> Resolution {
        self.template.resolved_by
    }
}

/// Resolve both the template and the special tokens for `model_path`.
///
/// Called once at startup, where `model_path` is known. Both halves read files,
/// and neither can change while the process runs.
pub fn resolve_for_model(model_path: &Path) -> ResolvedTemplate {
    ResolvedTemplate {
        template: resolve(model_path),
        tokens: special_tokens(model_path),
    }
}

/// Resolve a template for serving, in exactly the shape `AppState.chat_template`
/// holds: `None` when no tier produced one.
///
/// The `Resolution::None` check is not cosmetic. An empty template source
/// renders to an empty prompt, which reaches the model as a request to continue
/// nothing, so the handlers need to tell "no template" from "this template"
/// in order to fall back to the legacy join.
///
/// The check is [`ChatTemplate::is_usable`], which also refuses a **blank**
/// source, and that half is deliberately a **second layer**. Every tier that
/// reads a template already refuses a blank one through `non_blank` and falls
/// through to the next tier, which is the better fix and the one that closes
/// the defect: the tiers below may still find a real template, and a registry
/// guess beats the legacy join for a chat model. By here the tier walk is over,
/// so this can only refuse.
///
/// It is kept anyway because this is the single chokepoint every handler
/// depends on, and the paragraph above has promised since it was written that a
/// template reaching a handler renders to something — while guarding only the
/// `Resolution::None` half of that promise, which is exactly how a blank
/// `chat_template: ""` in a `tokenizer_config.json` got served. A tier added
/// later, or a `resolve` arm that builds a `ChatTemplate` without going through
/// `non_blank`, would reopen the same hole just as silently. Two layers,
/// because the outer one is a promise and the inner one is a behaviour, and the
/// promise has already outlived one behaviour that did not keep it.
///
/// **This exists so there is exactly one copy of that check.** There were four
/// — `api/mod.rs`'s startup plus a private `chat_template_for` in each of
/// `tests/api_result_metadata.rs`, `tests/chat_template_e2e.rs` and
/// `tests/fuel_engine_http.rs` — and each copy's doc comment explained that a
/// harness drifting from startup would silently measure a prompt no client ever
/// causes. Four copies of a rule is the mechanism by which they drift, which is
/// the same defect as the three copies of the `role: content` join this module
/// was written to remove.
pub fn resolve_for_serving(model_path: &Path) -> Option<std::sync::Arc<ResolvedTemplate>> {
    let t = resolve_for_model(model_path);
    if !t.template.is_usable() {
        // `Resolution::None` is already logged by `resolve`, naming the
        // directory and the remedy, so repeating it here would only bury it.
        // The blank case is the one this backstop exists for, and it is a bug
        // rather than a configuration problem — every tier is supposed to have
        // dropped a blank template and fallen through to the next one — so it
        // gets said out loud.
        if t.resolved_by() != Resolution::None {
            tracing::warn!(
                "the template resolved at {:?} for {} is blank; refusing to serve an empty prompt \
                 and falling back to the legacy join. A tier resolved a blank template instead of \
                 falling through, which is a bug in `resolve`.",
                t.resolved_by(),
                model_path.display()
            );
        }
        return None;
    }
    Some(std::sync::Arc::new(t))
}

// ─── The probe's report ─────────────────────────────────────────────────────
//
// The row type and the formatter live HERE rather than in `src/bin/
// lightbulb-probe.rs` so they are unit-testable without a model: `src/bin/*.rs`
// is a separate crate, and an integration test cannot reach into one. The
// binary keeps only the parts that genuinely need a checkpoint.

/// One candidate's result from a probe run.
#[derive(Debug, Clone)]
pub struct ProbeRow {
    /// Name of the candidate template.
    pub candidate: &'static str,
    /// The template source that produced this row.
    ///
    /// Carried, not re-looked-up by name. `Sidecar.template` is the SOURCE, and
    /// a row that holds only the name forces the selection step to go back to
    /// `registry::candidates()` and match on a string — which is the same "two
    /// values that must correspond, related only by convention" hazard the
    /// named fields below exist to remove, just moved into the one step that
    /// writes to disk.
    pub source: &'static str,
    /// Did generation stop on EOS rather than exhaust its budget?
    pub stopped_on_eos: bool,
    /// Tokens the model produced with this candidate.
    pub tokens_generated: usize,
    /// First line of what the model produced, for the operator to eyeball.
    ///
    /// **The caller enforces this shape; the formatter does not.** Build it with
    /// [`first_line_of`] rather than by hand — error text from `anyhow` and
    /// `minijinja` is routinely multi-line and long, and a raw newline in this
    /// field breaks the table into rows that look like extra candidates.
    pub first_line: String,
}

/// Reduce arbitrary model or error output to something that fits one table cell.
///
/// Split first, THEN truncate: truncating first can leave a newline inside the
/// 60 chars. Empty input yields an empty cell, which is a legitimate result — a
/// model that produced nothing.
pub fn first_line_of(text: &str) -> String {
    // First NON-BLANK line, not first line. Measured 2026-08-13 on the first
    // live probe run: the `llama2` candidate generated 17 tokens and rendered
    // as an empty cell, because its template ends `[/INST]` with no trailing
    // newline and the model opens its reply with one. The operator saw a blank
    // row for the candidate whose behaviour differed most — the exact row they
    // most needed to read. `lines().next()` was literally correct and useless.
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    if line.chars().count() <= 60 {
        line.to_string()
    } else {
        line.chars().take(57).collect::<String>() + "..."
    }
}

/// Format probe results as a per-candidate table.
///
/// **Reports every candidate, and never picks the winner.** Selection is
/// [`select_probe_winner`]'s job and is deliberately a separate step: an
/// operator reading this table must be able to see a board where two candidates
/// both fired, or none did, and draw their own conclusion. Printing only a
/// leader would hide exactly the cases where the probe should not be trusted —
/// which are precisely the boards selection refuses to act on.
///
/// Decoding is greedy, so each row is ONE deterministic generation, not a
/// sample. A row is reproducible; re-running the probe on the same checkpoint
/// and prompt must produce the same table.
pub fn format_probe_report(rows: &[ProbeRow]) -> String {
    let mut s = String::from("candidate   EOS   tokens  output\n");
    for r in rows {
        s.push_str(&format!(
            "{:<11} {:<5} {:<7} {}\n",
            r.candidate,
            if r.stopped_on_eos { "yes" } else { "no" },
            r.tokens_generated,
            r.first_line,
        ));
    }
    s
}

/// Which candidate, if any, a probe run may act on.
///
/// **Refuse rather than guess** — the whole design rests on this one rule. The
/// probe's conclusion is persisted at [`Resolution::Probe`], which [`resolve`]
/// reads BEFORE every other tier on the next server start, so a wrong answer
/// here outranks the checkpoint's own `tokenizer_config.json` indefinitely and
/// silently. Exactly one candidate stopping on EOS is the only board that
/// carries a signal; zero says none of these templates suits the checkpoint,
/// and two-or-more says the discriminator failed to discriminate. Neither of
/// those is a tie to break — they are results the operator has to see.
///
/// This lives here, beside [`ProbeRow`] and [`format_probe_report`], rather
/// than in `src/bin/lightbulb-probe.rs`, for the reason given above them:
/// `src/bin/*.rs` is a separate crate and no integration test can reach into
/// one. While this `match` sat in the binary it had no test of any kind, so the
/// safety property was asserted nowhere. The binary keeps only the parts that
/// genuinely need a checkpoint.
pub fn select_probe_winner(rows: &[ProbeRow]) -> anyhow::Result<&ProbeRow> {
    let fired: Vec<&ProbeRow> = rows.iter().filter(|r| r.stopped_on_eos).collect();
    match fired.as_slice() {
        [only] => Ok(only),
        // Refusal 1. Note what this does NOT claim: a model that failed to LOAD
        // cannot reach this message, because that aborts the probe at the first
        // candidate with the runner's own error. By here the model demonstrably
        // loaded and generated.
        [] => anyhow::bail!(
            "no candidate stopped on EOS, so none of these three templates suits this checkpoint. \
             (A model that failed to LOAD cannot reach this message — that aborts the probe at \
             the first candidate with the runner's own error.) Nothing was written."
        ),
        // Refusal 2. Do not tie-break: two templates that both end the turn
        // cleanly is a result the operator has to see, not one to guess past.
        // `many.len()` is printed rather than a literal `2` because three
        // candidates firing is the measured TinyLlama board, not a hypothetical.
        many => anyhow::bail!(
            "{} candidates stopped on EOS ({}). The probe cannot choose between them and will not \
             guess. Nothing was written.",
            many.len(),
            many.iter()
                .map(|r| r.candidate)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The candidate the OPERATOR named, having read the board `--accept` printed.
///
/// # Why this exists at all
///
/// [`select_probe_winner`]'s inference has been measured to carry no
/// information, on two checkpoints of deliberately opposite character — see
/// `src/bin/lightbulb-probe.rs`'s module docs for both boards. Every candidate
/// stopped on EOS both times, so the automatic rule refused both times; but the
/// two boards' OUTPUT TEXT separated the candidates immediately to a human. The
/// signal is in the text, and only a human is reading it, so the human's verdict
/// is what this function carries.
///
/// # `stopped_on_eos` is deliberately not consulted
///
/// **A row that did not fire EOS is still acceptable here, and that is the whole
/// feature.** Filtering by it first would re-impose exactly the discriminator
/// that was measured to be uninformative, and would reject the operator's
/// judgement in the one case they most need it: a checkpoint whose EOS never
/// stops generation (it is emitted as ordinary text, or the budget ran out
/// mid-answer) but whose correct candidate is obvious from what it wrote.
///
/// # The rows, not the registry
///
/// The row is located **in `rows`**, and the returned row's own
/// [`ProbeRow::source`] is what the caller writes to disk. Indexing
/// `registry::candidates()` by name and then indexing `rows` by that position is
/// the re-look-up hazard [`ProbeRow::source`] exists to remove: it agrees with
/// this function only for as long as the probe happens to build its board in
/// registry order.
///
/// The refusal names the valid candidates, because the operator is typing a name
/// they read off a table and a bare "not found" leaves them guessing at the
/// spelling of the very thing that was just printed. Those names come from
/// `registry::candidates()` — the set `--accept` will ever accept — so the
/// message is right even for a board that is short a row because a render
/// failed.
pub fn select_named_candidate<'a>(
    rows: &'a [ProbeRow],
    name: &str,
) -> anyhow::Result<&'a ProbeRow> {
    // NOT `.filter(|r| r.stopped_on_eos)`. See the docs above; that one line is
    // the difference between this function and the one it exists beside.
    match rows.iter().find(|r| r.candidate == name) {
        Some(row) => Ok(row),
        None => anyhow::bail!(
            "`{}` is not a candidate this probe measured. Valid candidates are: {}. Nothing was \
             written.",
            name,
            registry::candidates()
                .iter()
                .map(|(n, _)| *n)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

// ─── Not overwriting an answer better than the probe can produce ─────────────

/// What a probe run may do to a checkpoint, given what that checkpoint already
/// resolves to.
///
/// Three outcomes rather than a `bool`, because "write it" and "write it, and
/// say what is being replaced" are different operator experiences and only the
/// middle one is a judgement call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeOverride {
    /// Nothing resolves today. Write with no ceremony — this is the case the
    /// probe exists for.
    Proceed,
    /// A guess resolves today, or `--force` was given. Write, having first told
    /// the operator which answer is being replaced by which.
    Warn(String),
    /// Something more authoritative than any registry candidate resolves today.
    /// Refuse. `--force` is the deliberate act that gets past this.
    Refuse(String),
}

/// May a probe run persist its answer over what the checkpoint already resolves
/// to?
///
/// # The measured defect
///
/// Run 2026-08-13 against `HuggingFaceTB/SmolLM2-360M-Instruct`, which ships its
/// own `tokenizer_config.json` and therefore already resolved at
/// [`Resolution::TokenizerConfig`]:
///
/// ```text
/// lightbulb-probe <dir> --accept chatml --yes
/// → wrote lightbulb-chat-template.json … will now resolve at Resolution::Probe
/// → exit 0
/// ```
///
/// The probe replaced the checkpoint's own authoritative template with a
/// strictly worse approximation and reported success. Verified by diffing the
/// two afterwards: SmolLM2's own template injects a default system message
/// (`"You are a helpful AI assistant named SmolLM, trained by Hugging Face"`)
/// when the caller supplies none, and [`registry::CHATML`] does not. Since
/// [`resolve`] reads the sidecar FIRST, every later server start would have
/// prompted that model differently — and worse — than before the probe ran.
/// Nothing warned.
///
/// That is a silent downgrade carrying the authority of a measurement, which is
/// the defect class this module exists to remove.
///
/// # The tiers, and why each lands where it does
///
/// * [`Resolution::TokenizerConfig`] and [`Resolution::GgufMetadata`] —
///   refuse. The checkpoint's own chat template — `chat_template` in
///   `tokenizer_config.json` for a directory checkpoint, or the `.gguf`
///   file's own embedded metadata for a single-file one — is the model
///   author's declaration; a registry candidate is this project's
///   approximation of a family. No probe board can outrank that, because the
///   probe's three candidates are exactly the approximations.
/// * [`Resolution::Sidecar`] and [`Resolution::Probe`] — refuse. Both mean a
///   sidecar is already on disk: [`resolve`] returns the sidecar's OWN
///   `resolved_by`, so `Probe` can only have come from one, and it is precisely
///   what an earlier probe run leaves behind. Overwriting either silently is how
///   a considered earlier decision, and the `evidence` recording the board it
///   was made from, disappear with nothing to compare against.
/// * [`Resolution::VocabSignature`] and [`Resolution::Registry`] — warn and
///   proceed. These are guesses, which is what the probe is for; but the
///   operator is replacing one inference with another and should be told so.
/// * [`Resolution::None`] — proceed silently. The case the probe exists for.
///
/// # It classifies the ANSWER's authority, not the file it arrived in
///
/// [`resolve`] reports a sidecar's own `resolved_by`, so a sidecar can announce
/// itself as any of the seven. One recording `Registry` therefore lands in the
/// warn class rather than the refuse class, even though a file exists on disk.
/// That is the intended reading — what is being weighed is how good the current
/// answer is, and a pinned registry guess is still a registry guess — but it is
/// a real limit: the operator is warned rather than stopped, and the warning
/// describes the tier rather than the file. Both sidecar-shaped tiers that the
/// probe or a considered hand-written decision actually produce (`Probe` and
/// `Sidecar`) refuse.
///
/// # `force`
///
/// `force` turns the four refusals into warnings — it does not silence them.
/// What it must NOT do is anything else: the caller's other refusals
/// (nonexistent path, empty EOS, unfingerprintable checkpoint, and both
/// selection rules above) are unaffected by it, and it does not imply `--yes`.
/// On the two warn tiers it is a **no-op**, because there is nothing there to
/// force; the returned value is identical in both states.
///
/// # Pure, and in the library
///
/// It takes the resolution rather than a path, and returns the message rather
/// than printing it, so every row of the table above is testable without a model
/// or a filesystem. `src/bin/lightbulb-probe.rs` is a separate crate that no
/// integration test can reach into — which is exactly why the probe's selection
/// rules had no coverage at all while they lived there.
pub fn probe_override_check(current: Resolution, force: bool) -> ProbeOverride {
    // Deliberately no `_` arm. `Resolution` gains a variant whenever a tier is
    // added, and the answer a catch-all would give is `Proceed` — the silent
    // overwrite this function exists to prevent. A new tier must be classified
    // here, or the build fails.
    match current {
        Resolution::TokenizerConfig | Resolution::GgufMetadata => {
            if force {
                ProbeOverride::Warn(format!(
                    "--force: overriding Resolution::{current:?} — the checkpoint's own chat \
                     template, which is the model author's declaration — with a probe result. \
                     It will be read at Resolution::Probe, ahead of that template, on every \
                     later start."
                ))
            } else {
                ProbeOverride::Refuse(format!(
                    "this checkpoint already resolves at Resolution::{current:?} — it carries \
                     its own chat template, which is the model author's declaration and \
                     outranks any candidate this probe can offer. A sidecar written here would \
                     be read at Resolution::Probe, AHEAD of that template, on every later start, \
                     so a strictly worse approximation would replace it silently (measured on a \
                     directory checkpoint, SmolLM2-360M-Instruct, whose own template injects a \
                     default system message that registry::CHATML does not). Re-run with \
                     --force if overriding the checkpoint's own template is genuinely what you \
                     mean. Nothing was written."
                ))
            }
        }
        Resolution::Sidecar => {
            if force {
                ProbeOverride::Warn(
                    "--force: overwriting the sidecar this checkpoint already resolves by, \
                     recorded at Resolution::Sidecar. Its evidence is being discarded."
                        .to_string(),
                )
            } else {
                ProbeOverride::Refuse(
                    "this checkpoint already resolves at Resolution::Sidecar — a \
                     lightbulb-chat-template.json is already beside it, carrying its own evidence \
                     for a decision somebody already made. Silently overwriting one is how that \
                     decision disappears with nothing left to compare against. Read it, then \
                     re-run with --force if it should be replaced. Nothing was written."
                        .to_string(),
                )
            }
        }
        Resolution::Probe => {
            if force {
                ProbeOverride::Warn(
                    "--force: overwriting the sidecar this checkpoint already resolves by, \
                     recorded at Resolution::Probe by an earlier probe run. Its evidence — the \
                     board that answer was chosen from — is being discarded."
                        .to_string(),
                )
            } else {
                ProbeOverride::Refuse(
                    "this checkpoint already resolves at Resolution::Probe — an earlier probe run \
                     already wrote a sidecar beside it, and its evidence records the board that \
                     answer was chosen from. `resolve` reports a sidecar's OWN resolved_by, so \
                     this tier can only have come from one. Re-running silently would discard the \
                     only record of that measurement. Read it, then re-run with --force if it \
                     should be replaced. Nothing was written."
                        .to_string(),
                )
            }
        }
        // `force` is deliberately not consulted on either warn tier: there is
        // nothing to force past, and making the warning conditional on it would
        // hide the one fact the operator needs — that an existing answer, guess
        // though it is, is being replaced.
        Resolution::VocabSignature => ProbeOverride::Warn(
            "this checkpoint currently resolves at Resolution::VocabSignature — a guess from the \
             special tokens in its vocabulary, not a declaration. Writing a sidecar replaces that \
             inference with this one, at Resolution::Probe."
                .to_string(),
        ),
        Resolution::Registry => ProbeOverride::Warn(
            "this checkpoint currently resolves at Resolution::Registry — a heuristic match on \
             its path, not a declaration. Writing a sidecar replaces that inference with this \
             one, at Resolution::Probe."
                .to_string(),
        ),
        Resolution::None => ProbeOverride::Proceed,
    }
}

#[cfg(test)]
mod tool_history_tests {
    use super::*;

    const SOURCE: &str = "{% for m in messages %}{{ m.role }}:{{ m.content }}{% if m.tool_calls %}[calls:{% for c in m.tool_calls %}{{ c.function.name }}({{ c.function.arguments | tojson }}){% endfor %}]{% endif %}{% if m.tool_call_id %}[id:{{ m.tool_call_id }}]{% endif %}{% if m.name %}[name:{{ m.name }}]{% endif %}|{% endfor %}tools:{{ tools | length }}";

    fn template() -> ChatTemplate {
        ChatTemplate {
            source: SOURCE.to_string(),
            resolved_by: Resolution::Sidecar,
        }
    }

    /// Messages in the HF shape reach the template whole: an assistant turn's `tool_calls` and a tool result's
    /// `tool_call_id` and `name` are visible to it, and the plain `RawMessage` path still renders its `role` and
    /// `content` exactly as before (the control: the same template, no extra fields).
    #[test]
    fn tool_calls_and_tool_results_reach_the_template() {
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "weather in Paris?"}),
            serde_json::json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}),
            serde_json::json!({"role": "tool", "content": "sunny", "tool_call_id": "call_1", "name": "get_weather"}),
        ];
        let tools =
            vec![serde_json::json!({"type": "function", "function": {"name": "get_weather"}})];
        let out = template()
            .render_json_with_tools(&msgs, Some(&tools), "<s>", "</s>")
            .unwrap();
        assert_eq!(
            out,
            "user:weather in Paris?|assistant:[calls:get_weather({\"city\": \"Paris\"})]|tool:sunny[id:call_1][name:get_weather]|tools:1"
        );

        let raw = [RawMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let plain = template()
            .render_with_tools(&raw, Some(&tools), "<s>", "</s>")
            .unwrap();
        assert_eq!(plain, "user:hi|tools:1");
    }
}

#[cfg(test)]
mod strftime_now_cache_tests {
    use super::cached_strftime_now;
    use chrono::TimeZone;

    #[test]
    fn same_calendar_day_returns_identical_string_regardless_of_time_of_day() {
        let fmt = "%d %b %Y same-day-test";
        let morning = chrono::Local
            .with_ymd_and_hms(2026, 10, 1, 1, 0, 0)
            .unwrap();
        let evening = chrono::Local
            .with_ymd_and_hms(2026, 10, 1, 23, 59, 0)
            .unwrap();
        let a = cached_strftime_now(fmt, morning).unwrap();
        let b = cached_strftime_now(fmt, evening).unwrap();
        assert_eq!(
            a, b,
            "same calendar day must render identically regardless of time-of-day"
        );
    }

    #[test]
    fn calendar_day_rollover_refreshes_the_cached_string() {
        let fmt = "%d %b %Y rollover-test";
        let day1 = chrono::Local
            .with_ymd_and_hms(2026, 10, 1, 12, 0, 0)
            .unwrap();
        let day2 = chrono::Local
            .with_ymd_and_hms(2026, 10, 2, 12, 0, 0)
            .unwrap();
        let a = cached_strftime_now(fmt, day1).unwrap();
        let b = cached_strftime_now(fmt, day2).unwrap();
        assert_ne!(a, b, "a new calendar day must refresh the cached string");
        assert!(a.contains("01 Oct 2026"), "got {a:?}");
        assert!(b.contains("02 Oct 2026"), "got {b:?}");
    }

    #[test]
    fn an_invalid_format_string_is_rejected() {
        let err = cached_strftime_now("%Q", chrono::Local::now()).unwrap_err();
        assert!(err.contains("unsupported format string"), "got {err:?}");
    }
}

#[cfg(test)]
mod generation_tag_tests {
    use super::*;

    fn render(source: &str) -> anyhow::Result<String> {
        ChatTemplate {
            source: source.to_string(),
            resolved_by: Resolution::TokenizerConfig,
        }
        .render(&[], "", "")
    }

    #[test]
    fn emits_its_body_with_every_whitespace_marker() {
        for source in [
            "a\n{% generation %}\nb\n{% endgeneration %}\nc",
            "a\n{%- generation -%}\nb\n{%- endgeneration -%}\nc",
            "a\n{%+ generation +%}\nb\n{%+ endgeneration +%}\nc",
            "a\n  {%generation%}\nb\n  {%endgeneration%}\nc",
        ] {
            let plain = source
                .replace("endgeneration", "endwith")
                .replace("generation", "with");
            assert_eq!(
                render(source).unwrap(),
                render(&plain).unwrap(),
                "{source:?}"
            );
        }
    }

    #[test]
    fn a_set_inside_does_not_leak_out() {
        let source = "{% set x = 'out' %}{% generation %}{% set x = 'in' %}{{ x }}{% endgeneration %} {{ x }}";
        assert_eq!(render(source).unwrap(), "in out");
    }

    #[test]
    fn other_text_is_left_alone_and_an_unclosed_tag_is_an_error() {
        let source = "{% if add_generation_prompt %}generation {{ 'endgeneration' }}{% endif %}";
        assert_eq!(generation_tags_as_with(source), source);
        assert!(render("{% generation %}x").is_err());
    }
}

#[cfg(test)]
mod tojson_tests {
    use super::*;

    fn render(source: &str) -> String {
        ChatTemplate {
            source: source.to_string(),
            resolved_by: Resolution::TokenizerConfig,
        }
        .render(&[], "", "")
        .unwrap()
    }

    // Expected strings are `json.dumps(v, ensure_ascii=..., indent=...)` of the same value.
    #[test]
    fn writes_what_json_dumps_writes() {
        let v = "{% set v = {'a': \"<é & '😀'>\", 'b': [1, 2.5, true, none], 'c': {}} %}";
        assert_eq!(
            render(&format!("{v}{{{{ v | tojson }}}}")),
            r#"{"a": "<é & '😀'>", "b": [1, 2.5, true, null], "c": {}}"#
        );
        assert_eq!(
            render(&format!("{v}{{{{ v | tojson(ensure_ascii=true) }}}}")),
            r#"{"a": "<\u00e9 & '\ud83d\ude00'>", "b": [1, 2.5, true, null], "c": {}}"#
        );
        assert_eq!(
            render("{{ {'a': [1, 2], 'b': {}} | tojson(indent=2) }}"),
            "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {}\n}"
        );
    }
}
