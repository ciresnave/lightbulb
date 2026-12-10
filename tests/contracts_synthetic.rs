// SPDX-License-Identifier: MIT OR Apache-2.0
//! Output contracts through a real `ModelRunner` on the constant-output synthetic checkpoint
//! (ROADMAP C1): the CI-run twin of `contracts_live.rs`, which needs a trained model.
//!
//! The model emits `tok7` and nothing else, so whether a contract can be satisfied is decided by
//! its choices alone and the attempt counts are exact. These say nothing about whether a trained
//! model follows a contract instruction; that stays in `contracts_live.rs`.

mod support;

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
