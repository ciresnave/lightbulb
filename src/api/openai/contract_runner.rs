// SPDX-License-Identifier: MIT OR Apache-2.0
//! [`execute_contract`] wired to a live model runner.
//!
//! This sits in `api` because it renders each attempt with the chat template,
//! the same way the HTTP handler does; `contracts` itself knows nothing about
//! prompt formatting.

use crate::api::chat_template::ResolvedTemplate;
use crate::contracts::executor::{ContractExecutionResult, execute_contract};
use crate::contracts::{OutputContractSpec, validation::RawMessage};

/// Run `execute_contract` using a live [`ModelRunner`] sender.
///
/// This is the public entry point for code that already holds an
/// `mpsc::Sender<InferenceJob>` (e.g. integration tests, CLI tools) and
/// doesn't want to wire up the closure manually.
///
/// `template` is the checkpoint's resolved chat template, exactly as
/// `AppState.chat_template` holds it: `None` when no tier produced one, in
/// which case each attempt falls back to the legacy join. It is a parameter
/// rather than something this function resolves for itself because resolution
/// reads files and its answer cannot change while the process runs — the HTTP
/// server resolves once at startup, and a caller here should pass the same
/// value rather than re-deriving a possibly different one.
///
/// [`ModelRunner`]: crate::model_fuel::model_runner::ModelRunner
pub async fn execute_contract_with_runner(
    tx: std::sync::mpsc::SyncSender<crate::engine::InferenceJob>,
    template: Option<std::sync::Arc<ResolvedTemplate>>,
    messages: &[RawMessage],
    model_id: &str,
    primary: &OutputContractSpec,
    max_attempts: u32,
    fallbacks: &[OutputContractSpec],
    max_new_tokens: usize,
    temperature: f64,
) -> anyhow::Result<ContractExecutionResult> {
    execute_contract(
        messages,
        model_id,
        primary,
        max_attempts,
        fallbacks,
        move |msgs: Vec<RawMessage>| {
            let tx = tx.clone();
            // The same builder `/v1/chat/completions` uses, which is the point:
            // `add_special_tokens` is a property of the prompt, and letting
            // this site decide it separately is how the two answers drift. A
            // templated prompt already carries the checkpoint's BOS, so `true`
            // here would send the model two — see `chat::build_prompt_from_raw`.
            //
            // Sharing the builder pins the logic, not this call: replacing it
            // with `BuiltPrompt::raw(legacy_join(&msgs))` reverts the change
            // here alone. `chat::tests::
            // the_contract_path_renders_each_attempt_without_a_second_bos`
            // guards this site specifically; its sibling
            // `..._http_contract_path_...` guards the handler's call.
            let prompt =
                super::chat::build_prompt_from_raw(template.as_deref(), &msgs, Default::default());
            let in_reasoning =
                super::reasoning::starts_in_reasoning(template.as_deref(), &prompt.text);
            async move {
                use crate::engine::InferenceJob;
                use crate::engine::model_runner::ResponseMode;
                let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
                let job = InferenceJob {
                    id: uuid::Uuid::new_v4().to_string(),
                    prompt: prompt.text,
                    max_new_tokens,
                    temperature,
                    seed: None,
                    extras: Default::default(),
                    add_special_tokens: prompt.add_special_tokens,
                    // This wrapper has no HTTP request to read a priority
                    // header from (see `chat::priority_from_headers`) --
                    // its callers are integration tests and CLI tools, not
                    // the `/v1/chat/completions` handler.
                    priority: crate::engine::Priority::Normal,
                    response_mode: ResponseMode::Complete(resp_tx),
                };
                use std::sync::mpsc::TrySendError;
                match tx.try_send(job) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) => {
                        return Err(anyhow::Error::new(
                            crate::engine::model_runner::QueueFullError,
                        ));
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        return Err(anyhow::anyhow!(
                            "failed to send inference job: the model runner thread is gone"
                        ));
                    }
                }
                resp_rx
                    .await
                    .map_err(|e| anyhow::anyhow!("inference runner dropped: {}", e))?
                    .map(|r| super::reasoning::answer_only(r, in_reasoning))
            }
        },
    )
    .await
}
