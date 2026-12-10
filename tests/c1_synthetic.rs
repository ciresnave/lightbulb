// SPDX-License-Identifier: MIT OR Apache-2.0
//! CI-run tests on the synthetic checkpoints (ROADMAP C1). One target, so every `support`
//! generator it compiles is also used.

mod support;

mod contracts {
    //! Output contracts through a real `ModelRunner` on the constant-output synthetic checkpoint
    //! (ROADMAP C1): the CI-run twin of `contracts_live.rs`, which needs a trained model.
    //!
    //! The model emits `tok7` and nothing else, so whether a contract can be satisfied is decided by
    //! its choices alone and the attempt counts are exact. These say nothing about whether a trained
    //! model follows a contract instruction; that stays in `contracts_live.rs`.

    use super::support;
    use lightbulb::api::openai::contract_runner::execute_contract_with_runner;
    use lightbulb::contracts::executor::ContractExecutionResult;
    use lightbulb::contracts::{ContractOutput, OutputContractSpec, validation::RawMessage};
    use lightbulb::engine::{MemoryAwareConfig, MemoryAwareScheduler};
    use lightbulb::model_fuel::model_runner::ModelRunner;

    fn choices(words: &[&str]) -> OutputContractSpec {
        OutputContractSpec::EnumChoice {
            choices: words.iter().map(|w| w.to_string()).collect(),
            case_sensitive: false,
            allow_index: false,
        }
    }

    /// Run one contract request against a fresh runner whose every generated token is `tok7`, one
    /// token per attempt.
    async fn run(
        primary: OutputContractSpec,
        max_attempts: u32,
        fallbacks: &[OutputContractSpec],
    ) -> ContractExecutionResult {
        let model = tempfile::tempdir().expect("tempdir");
        support::write_constant_output_checkpoint(
            model.path(),
            &support::SyntheticArchitecture::default(),
            7,
        )
        .expect("writing the constant-output checkpoint");

        let (tx, _control) = ModelRunner::start(
            model.path(),
            1,
            512,
            Some("f32".to_string()),
            8,
            std::sync::Arc::new(std::sync::Mutex::new(
                lightbulb::cache::PrefixCacheStats::default(),
            )),
            std::sync::Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
                MemoryAwareConfig::default(),
            ))),
        )
        .expect("starting the runner");

        let messages = [RawMessage {
            role: "user".to_string(),
            content: "tok5 tok6".to_string(),
        }];
        execute_contract_with_runner(
            tx,
            None,
            &messages,
            "synthetic",
            &primary,
            max_attempts,
            fallbacks,
            1,
            0.0,
        )
        .await
        .expect("the contract run failed")
    }

    #[tokio::test]
    async fn a_satisfiable_contract_parses_on_the_first_attempt() {
        let r = run(choices(&["tok7", "tok8"]), 3, &[]).await;
        assert!(r.result.parse_success, "{:?}", r.final_text);
        assert_eq!(r.result.attempts, 1);
        assert_eq!(r.completion_tokens, 1);
        assert!(
            matches!(&r.result.output, ContractOutput::EnumChoice { choice } if choice == "tok7"),
            "{:?}",
            r.result.output
        );
    }

    #[tokio::test]
    async fn an_exhausted_primary_contract_falls_back() {
        let r = run(
            choices(&["alpha", "beta"]),
            2,
            &[choices(&["tok7", "tok8"])],
        )
        .await;
        assert!(r.result.parse_success, "{:?}", r.final_text);
        // Two failed primary attempts, then the fallback's first.
        assert_eq!(r.result.attempts, 3);
        // Tokens are summed over the discarded attempts too.
        assert_eq!(r.completion_tokens, 3);
    }

    #[tokio::test]
    async fn an_unsatisfiable_contract_reports_failure_after_every_attempt() {
        let r = run(choices(&["alpha", "beta"]), 2, &[choices(&["gamma"])]).await;
        assert!(!r.result.parse_success, "{:?}", r.result.output);
        assert_eq!(r.result.attempts, 4);
        assert_eq!(r.completion_tokens, 4);
        assert_eq!(r.final_text.trim(), "tok7");
    }
}

mod prefill_vs_decode {
    //! A prefill of N tokens and a prefill of fewer tokens followed by decode steps must predict the
    //! same next token (ROADMAP C1): the CI-run twin of `c1_prefill_vs_decode.rs`, which needs a GGUF
    //! checkpoint.
    //!
    //! A decode step reads the KV cache and a single-pass prefill does not, so a cache that is written
    //! or read wrongly makes the two disagree. The checkpoint has random weights, so every prediction
    //! depends on the tokens before it.

    use super::support;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use lightbulb::api::{ApiConfig, AppState};
    use lightbulb::engine::{MemoryAwareConfig, MemoryAwareScheduler};
    use lightbulb::model_fuel::model_runner::ModelRunner;
    use tower::ServiceExt;

    /// 12 prompt tokens and 10 generated ones, so the sequence crosses the 16-slot KV block boundary.
    const PROMPT: &str = "tok5 tok9 tok13 tok21 tok34 tok55 tok89 tok8 tok3 tok2 tok44 tok61";
    const GENERATED: usize = 10;

    pub(super) fn app(model: &std::path::Path) -> axum::Router {
        let scheduler = std::sync::Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
            MemoryAwareConfig::default(),
        )));
        let (tx, ctrl_tx) = ModelRunner::start(
            model,
            1,
            512,
            Some("f32".to_string()),
            8,
            std::sync::Arc::new(std::sync::Mutex::new(
                lightbulb::cache::PrefixCacheStats::default(),
            )),
            scheduler.clone(),
        )
        .expect("starting the runner");
        let state = AppState {
            scheduler,
            config: ApiConfig::default(),
            pg_backend: None,
            manager: None,
            models: lightbulb::api::ModelRegistry::single(
                "lightbulb-default",
                lightbulb::api::ModelEntry {
                    inference_tx: Some(tx),
                    cache_control: Some(ctrl_tx),
                    chat_template: None,
                    ..Default::default()
                },
            ),
            eos_monitor: Default::default(),
            security_sinks: Vec::new(),
            cache_stats: Default::default(),
            live_system: lightbulb::api::new_shared_system_metrics(),
            queue_depth: Default::default(),
        };
        lightbulb::api::openai::routes().with_state(state)
    }

    /// Greedy completion of `prompt`: the generated words and the prompt token count.
    async fn complete(app: &axum::Router, prompt: &str, max_tokens: usize) -> (Vec<String>, u64) {
        let body = serde_json::json!({
            "model": "lightbulb-default",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .expect("router returned no response");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let text = v["choices"][0]["text"].as_str().expect("no text");
        eprintln!("{max_tokens} after {prompt:?}: {text:?}");
        (
            text.split_whitespace().map(str::to_string).collect(),
            v["usage"]["prompt_tokens"].as_u64().expect("no usage"),
        )
    }

    #[tokio::test]
    async fn a_longer_prefill_predicts_what_the_decode_steps_predicted() {
        let model = tempfile::tempdir().expect("tempdir");
        support::write_synthetic_checkpoint(
            model.path(),
            &support::SyntheticArchitecture::default(),
        )
        .expect("writing the synthetic checkpoint");
        let app = app(model.path());

        let prompt_len = PROMPT.split_whitespace().count() as u64;
        let (decoded, n) = complete(&app, PROMPT, GENERATED).await;
        assert_eq!(n, prompt_len, "each word must be one token");
        assert_eq!(decoded.len(), GENERATED, "{decoded:?}");
        // Without this, a model that repeats one token would pass whatever the cache held.
        assert!(
            decoded.iter().any(|w| w != &decoded[0]),
            "the output does not vary: {decoded:?}"
        );

        // Feed the first k generated tokens back as prompt: the prefill must then predict token k+1.
        // Each on a fresh runner, so no prompt can reuse KV blocks an earlier request wrote.
        for k in 1..GENERATED {
            let prompt = format!("{PROMPT} {}", decoded[..k].join(" "));
            let (next, n) = complete(&self::app(model.path()), &prompt, 1).await;
            assert_eq!(n, prompt_len + k as u64, "precondition: k tokens appended");
            assert_eq!(next, decoded[k..=k], "after {k} generated tokens");
        }
    }
}

mod response_format {
    //! `response_format` over HTTP, both outcomes (ROADMAP C1): the CI-run twin of
    //! `response_format_live.rs`, which needs a trained model.
    //!
    //! The constant-output checkpoint with its one token renamed to `{}` answers every request with
    //! an empty JSON object, so the request's format alone decides between a 200 and a 502. These say
    //! nothing about whether a trained model follows the format instruction.

    use super::support;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    async fn chat(response_format: serde_json::Value) -> (StatusCode, String) {
        let model = tempfile::tempdir().expect("tempdir");
        support::write_constant_output_checkpoint(
            model.path(),
            &support::SyntheticArchitecture::default(),
            7,
        )
        .expect("writing the constant-output checkpoint");
        let path = model.path().join("tokenizer.json");
        let tokenizer = std::fs::read_to_string(&path).expect("reading the tokenizer");
        assert_eq!(tokenizer.matches("\"tok7\"").count(), 1, "{tokenizer}");
        std::fs::write(&path, tokenizer.replace("\"tok7\"", "\"{}\"")).expect("renaming tok7");

        let body = serde_json::json!({
            "model": "lightbulb-default",
            "messages": [{"role": "user", "content": "tok5 tok6"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "response_format": response_format,
        });
        let resp = super::prefill_vs_decode::app(model.path())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .expect("router returned no response");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    #[tokio::test]
    async fn a_reply_in_the_format_is_returned() {
        let (status, body) = chat(serde_json::json!({"type": "json_object"})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "{}", "{body}");
    }

    #[tokio::test]
    async fn a_reply_that_breaks_the_schema_is_a_502_after_every_attempt() {
        let (status, body) = chat(serde_json::json!({"type": "json_schema",
            "json_schema": {"name": "capital",
                "schema": {"type": "object", "required": ["city"]}}}))
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
        assert!(body.contains("3 of 3 attempts"), "{body}");
    }
}

mod forward_properties {
    //! Two properties of the cached forward pass, on the random-weight synthetic checkpoint (ROADMAP
    //! C1): the CI-run twins of `c8_cache_capacity_does_not_leak_into_values` and
    //! `c10_forward_returns_the_last_position_not_an_earlier_one` in `model_fuel_golden.rs`.

    use super::support;
    use fuel::Device;
    use fuel::inference_context::{InferenceContext, KvCache};
    use lightbulb::model_fuel::generate::{argmax, generate_greedy};
    use lightbulb::model_fuel::loader::LoadedLlama;
    use lightbulb::model_fuel::loader_f32::load_llama_f32_from_dir;

    const PROMPT: [u32; 5] = [5, 9, 13, 21, 34];
    const STEPS: usize = 4;

    fn load() -> LoadedLlama {
        let model = tempfile::tempdir().expect("tempdir");
        support::write_synthetic_checkpoint(
            model.path(),
            &support::SyntheticArchitecture::default(),
        )
        .expect("writing the synthetic checkpoint");
        load_llama_f32_from_dir(model.path()).expect("loading the synthetic checkpoint")
    }

    /// The logits of the prefill and of each greedy decode step, with a KV cache of `capacity` slots.
    fn logits(
        loaded: &LoadedLlama,
        prompt: &[u32],
        steps: usize,
        capacity: usize,
    ) -> Vec<Vec<f32>> {
        let c = &loaded.config;
        let device = Device::cpu();
        let mut cache = KvCache::with_capacity(
            c.n_layers,
            c.n_kv_heads,
            c.head_dim,
            capacity,
            fuel::DType::F32,
            &device,
        )
        .expect("allocating the KV cache");
        let mut ctx = InferenceContext::new(device);
        let mut session = None;
        let mut forward = |tokens: &[u32]| {
            loaded
                .model
                .forward_with_kv_context_persistent(tokens, &mut cache, &mut ctx, &mut session)
                .expect("forward")
        };
        let mut all = vec![forward(prompt)];
        for _ in 0..steps {
            let next = argmax(all.last().expect("at least the prefill"));
            all.push(forward(&[next]));
        }
        all
    }

    fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
        rows.iter()
            .map(|r| r.iter().map(|x| x.to_bits()).collect())
            .collect()
    }

    #[test]
    fn cache_capacity_does_not_change_any_logit() {
        let loaded = load();
        let tight = PROMPT.len() + STEPS + 1;
        let small = logits(&loaded, &PROMPT, STEPS, tight);
        let large = logits(&loaded, &PROMPT, STEPS, tight + 40);
        assert_eq!(small.len(), STEPS + 1);
        // Without this, a forward that ignores its input would pass whatever the capacity did.
        assert_ne!(bits(&small[..1]), bits(&small[1..2]));
        assert_eq!(bits(&small), bits(&large));

        // The loop above is what `generate_greedy` decides on.
        let predicted: Vec<u32> = small[..STEPS].iter().map(|l| argmax(l)).collect();
        let generated = generate_greedy(&loaded, &PROMPT, STEPS, None).expect("generating");
        assert_eq!(predicted, generated);
    }

    #[test]
    fn a_prefill_returns_the_logits_of_its_last_position() {
        let loaded = load();
        let full = logits(&loaded, &PROMPT, 0, PROMPT.len() + 1);
        let short = logits(&loaded, &PROMPT[..PROMPT.len() - 1], 0, PROMPT.len() + 1);
        // The two prompts agree at every position but the last, so a forward that returned a fixed
        // earlier position would give bit-identical rows.
        assert_ne!(bits(&full), bits(&short));
    }
}
