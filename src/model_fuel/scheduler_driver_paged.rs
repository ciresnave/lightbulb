// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `FuelPagedSchedulerDriver` adapter: wraps
//! `fuel_inference::multi_session::PagedSessionScheduler` so
//! `crate::engine::scheduled_runner::run_scheduled_jobs` can drive any
//! `PagedDecodeModel` through Fuel's paged-KV scheduler — the paged-storage
//! sibling of `scheduler_driver.rs`'s `FuelSchedulerDriver`, which wraps the
//! older block-reservation `SessionScheduler`. Both exist side by side so a
//! caller can choose per arm; `scheduled_llama_engine.rs` currently builds
//! every `ServingDriverInner` arm from this one.
//!
//! `#[allow(dead_code)]`: same reason as `scheduler_driver.rs` — live under
//! `ModelRunner::start`'s `fuel-engine` arm, but the default-feature clippy
//! gate still builds this file without that feature enabled.
#![allow(dead_code)]

use std::collections::HashMap;

use fuel::Device;
use fuel::kv_block_pool::PrefixId;
use fuel::lazy::SamplingStrategy;
use fuel::sampling::SamplingParams;
use fuel_inference::multi_session::{
    KvBudget, PagedDecodeModel, PagedSchedulePolicy, PagedSessionScheduler, SessionId, SessionPhase,
};

use crate::engine::model_runner::SamplingExtras;
use crate::engine::scheduled_runner::{
    AdmitError, FinishOutcome, RawLogprob, SchedulerDriver, StopReason,
};

/// The scheduling policy the serving path runs with. `Priority` makes the
/// request's `X-Lightbulb-Priority` header (delivered to
/// [`SchedulerDriver::set_priority`] right after admission) decide the ORDER in
/// which live sessions are served within each scheduler tick -- prefill first,
/// then decode -- and so who finds free pool blocks first when the pool is
/// tight. It does not limit how many sessions advance per tick (`max_batch`
/// only chunks the batched forward), so under light load every session still
/// advances every tick and the effect is small. Under `AdmissionOrder` the
/// priority was recorded and ignored. Ties keep admission order, so with every
/// request at the default priority behaviour is unchanged. PM ruling
/// 2026-10-25 (ROADMAP audit B4). The test below pins this constant.
pub(crate) const SERVING_SCHEDULE_POLICY: PagedSchedulePolicy = PagedSchedulePolicy::Priority;

/// Adapts a Fuel [`PagedSessionScheduler`] to [`SchedulerDriver`].
///
/// # Admission is optimistic, not pre-checked
///
/// Unlike `SessionScheduler` (whose `add_session` is pre-checked against
/// `kv_blocks_required`/`kv_free_blocks`, so a caller can tell "no room right
/// now" apart from "this request can never be admitted" — see
/// `FuelSchedulerDriver::try_admit`), `PagedSessionScheduler::add_session`'s
/// own doc comment is explicit: "Admit a session from a prompt (optimistic —
/// no up-front block reservation)." There is no `kv_blocks_required`
/// equivalent on this type to pre-check against. A session that genuinely
/// can't fit is therefore never rejected AT ADMISSION — it is admitted, and
/// the pool exhaustion surfaces later, in `step`'s `prefill_pass`, as a
/// per-session error (`StepReport::errored`) that finishes just that session
/// with `Finished`-with-error, isolated from every other session.
///
/// So `try_admit` below can only ever return [`AdmitError::Rejected`] (for a
/// structurally invalid request — empty prompt, zero budget) and NEVER
/// [`AdmitError::NoCapacity`] — there is no earlier point at which "no
/// capacity" is knowable. `step`/`reap_finished` instead surface a
/// capacity-exhausted session as [`FinishOutcome::Failed`], which
/// `run_scheduled_jobs` already handles (reports the request as failed,
/// never retries it) — this is the first driver to actually exercise that
/// arm; `FuelSchedulerDriver`'s pre-check made it unreachable in practice.
pub(crate) struct FuelPagedSchedulerDriver<'m, M: PagedDecodeModel> {
    scheduler: PagedSessionScheduler<'m, M>,
    eos_ids: Option<Vec<u32>>,
    next_seed: u64,
    /// Passed to `step_batched` every tick. `1` degrades to the same serial
    /// behavior as `step()` (`PagedSessionScheduler::step_batched`'s own doc:
    /// "singletons... fall back to serial"), so this is always safe to call
    /// unconditionally rather than branching on whether batching is wanted.
    max_batch: usize,
    /// Mirrors `FuelSchedulerDriver::seen_counts` exactly — same
    /// prefill-then-immediately-decode-advance double-count this tick
    /// applies to `PagedSessionScheduler::step`/`step_batched` too (same
    /// `StepReport` shape, same "Decode-ready set includes sessions just
    /// prefilled above" structure). See that struct's doc comment for the
    /// full reasoning.
    seen_counts: HashMap<SessionId, usize>,
    /// Logprobs gathered per session as it advances (a session is gone from Fuel once reaped). Only sessions
    /// admitted with `SamplingExtras::logprobs` ever get an entry.
    logprobs: HashMap<SessionId, Vec<RawLogprob>>,
    /// The entries recorded by the last `step`, for streaming; drained by `take_step_logprobs`.
    fresh_logprobs: Vec<(SessionId, RawLogprob)>,
    /// Sessions `step`/`step_batched` reported in `StepReport::errored` this
    /// tick or an earlier one, not yet reaped. `reap_finished` drains this
    /// instead of guessing `StopReason` from the (irrelevant — a failed
    /// session's `tokens` is just its untouched prompt) returned tokens.
    errored: HashMap<SessionId, String>,
    /// The tokenizer's vocabulary size, when the caller set it: a `logit_bias` id at or past it is refused at
    /// admission (see `set_vocab_limit`).
    vocab_limit: Option<usize>,
}

impl<'m, M: PagedDecodeModel> FuelPagedSchedulerDriver<'m, M> {
    pub(crate) fn new(
        model: &'m M,
        budget: KvBudget,
        dtype: fuel::DType,
        device: &Device,
        policy: PagedSchedulePolicy,
        max_batch: usize,
        eos_ids: Option<Vec<u32>>,
    ) -> fuel::Result<Self> {
        let mut scheduler = PagedSessionScheduler::new(model, budget, dtype, device)?;
        scheduler.set_policy(policy);
        Ok(Self {
            scheduler,
            eos_ids,
            next_seed: 0,
            max_batch: max_batch.max(1),
            seen_counts: HashMap::new(),
            logprobs: HashMap::new(),
            fresh_logprobs: Vec::new(),
            errored: HashMap::new(),
            vocab_limit: None,
        })
    }

    /// Refuse, at admission, a `logit_bias` naming a token id at or past `limit`. Fuel checks the vocabulary only
    /// when it samples, which fails the session on its first step (after the response is committed); this turns
    /// that into a rejection the API can answer with a 400. The model trait carries no vocabulary size, so the
    /// caller passes the tokenizer's.
    pub(crate) fn set_vocab_limit(&mut self, limit: usize) {
        self.vocab_limit = Some(limit);
    }

    /// `Err` when `extras` biases a token the tokenizer does not have.
    fn check_bias_ids(&self, extras: &SamplingExtras) -> Result<(), AdmitError> {
        let Some(limit) = self.vocab_limit else {
            return Ok(());
        };
        match extras
            .logit_bias
            .iter()
            .find(|(id, _)| *id as usize >= limit)
        {
            Some((id, _)) => Err(AdmitError::Rejected(format!(
                "`logit_bias` names token {id}, which is outside the vocabulary of {limit} tokens"
            ))),
            None => Ok(()),
        }
    }

    /// The sampling strategy for one admission. A request-supplied `seed` is used as given; otherwise the
    /// driver's own counter supplies one (so two unseeded requests still differ). The counter advances on every
    /// admission, seeded or not, so the unseeded sequence depends on admission order only. Greedy
    /// (`temperature <= 0`) ignores the seed: there is nothing random to seed.
    fn strategy_for(&mut self, temperature: f64, seed: Option<u64>) -> SamplingStrategy {
        let counter = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        if temperature <= 0.0 {
            SamplingStrategy::Greedy
        } else {
            SamplingStrategy::Temperature {
                temp: temperature as f32,
                seed: seed.unwrap_or(counter),
            }
        }
    }

    /// The full `SamplingParams` for an admission that carries `top_p` or a penalty. The seed is chosen exactly as
    /// `strategy_for` chooses it (request seed, else the advancing counter), so a request that adds a penalty does
    /// not change which seed it would otherwise have drawn.
    fn params_for(
        &mut self,
        temperature: f64,
        seed: Option<u64>,
        extras: &SamplingExtras,
    ) -> SamplingParams {
        let counter = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        SamplingParams {
            temperature: temperature as f32,
            top_p: extras.top_p,
            presence_penalty: extras.presence_penalty,
            frequency_penalty: extras.frequency_penalty,
            top_k: extras.top_k,
            min_p: extras.min_p,
            repetition_penalty: extras.repetition_penalty,
            logprobs: extras.logprobs,
            // Fuel adds the bias before temperature and the top-k/top-p/min-p filters, and refuses an id outside
            // the vocabulary at admission (reported as `AdmitError::Rejected`).
            logit_bias: extras.logit_bias.clone(),
            seed: seed.unwrap_or(counter),
        }
    }

    /// Append session `id`'s logprobs from generated-token index `already_seen` on (the ones recorded since the
    /// last tick). Fuel records nothing for a session that did not ask, so those never get an entry.
    fn collect_logprobs(&mut self, id: SessionId, already_seen: usize) {
        let Some(recorded) = self.scheduler.session_logprobs(id) else {
            return;
        };
        if recorded.is_empty() {
            return;
        }
        let new: Vec<RawLogprob> = recorded
            .iter()
            .skip(already_seen)
            .map(|lp| RawLogprob {
                logprob: lp.logprob,
                top: lp.top.clone(),
            })
            .collect();
        self.fresh_logprobs
            .extend(new.iter().cloned().map(|raw| (id, raw)));
        self.logprobs.entry(id).or_default().extend(new);
    }

    /// Register donor `id`'s first `blocks` fully-filled blocks as a shared
    /// prefix other sessions can later splice from — the pool-level
    /// counterpart to `BlockPrefixIndexFor::lookup` already having decided
    /// WHICH donor and how many blocks (`src/model_fuel/policies.rs`). `Err`
    /// if `id` is unknown, or if its blocks aren't all filled yet (e.g. still
    /// mid-prefill) — never a panic. The caller (`ServingDriver::try_admit`)
    /// falls back to an ordinary admission on any `Err` here; sharing is a
    /// speed optimization, never a correctness requirement.
    pub(crate) fn register_prefix(
        &mut self,
        id: SessionId,
        blocks: usize,
    ) -> fuel::Result<PrefixId> {
        self.scheduler.register_prefix(id, blocks)
    }

    /// Release a previously registered prefix. Safe even while live sharers
    /// still reference its blocks: `PagedSessionScheduler::release_prefix`'s
    /// own doc comment says a sharer's splice already bumped an independent
    /// refcount, so releasing the original registration only frees blocks no
    /// live sharer still needs.
    pub(crate) fn release_prefix(&mut self, prefix: PrefixId) -> fuel::Result<()> {
        self.scheduler.release_prefix(prefix)
    }

    /// Free KV pool blocks right now. Admission here is optimistic (see the struct doc), so this is the only
    /// pre-check a caller has against pool pressure.
    pub(crate) fn kv_free_blocks(&self) -> usize {
        self.scheduler.kv_free_blocks()
    }

    /// Admit a session that reuses `prefix`'s KV instead of a cold prefill —
    /// same sampling-strategy construction as `try_admit` above, the
    /// prefix-sharing counterpart. Every rejection here (empty prompt, zero
    /// budget, an unknown/refused prefix, or a prompt no longer than the
    /// shared prefix) is structural, exactly like `try_admit`'s own —
    /// `AdmitError::Rejected`, never `NoCapacity`.
    pub(crate) fn try_admit_sharing_prefix(
        &mut self,
        prefix: PrefixId,
        prompt: &[u32],
        max_new: usize,
        temperature: f64,
        seed: Option<u64>,
        extras: SamplingExtras,
    ) -> Result<SessionId, AdmitError> {
        self.check_bias_ids(&extras)?;
        let eos = self.eos_ids.clone();
        let admitted = if extras.is_default() {
            let strategy = self.strategy_for(temperature, seed);
            self.scheduler
                .add_session_sharing_prefix(prefix, prompt, strategy, eos, max_new)
        } else {
            let params = self.params_for(temperature, seed, &extras);
            self.scheduler
                .add_session_sharing_prefix_with_params(prefix, prompt, params, eos, max_new)
        };
        self.capture_if_asked(admitted, extras)
    }

    /// Opt a just-admitted session into prompt scoring when its request asked (before its first step, as Fuel
    /// requires); pass an admission error through.
    fn capture_if_asked(
        &mut self,
        admitted: fuel::Result<SessionId>,
        extras: SamplingExtras,
    ) -> Result<SessionId, AdmitError> {
        let id = admitted.map_err(|e| AdmitError::Rejected(e.to_string()))?;
        if extras.prompt_logprobs {
            self.scheduler
                .capture_prompt_logprobs(id)
                .map_err(|e| AdmitError::Rejected(e.to_string()))?;
        }
        Ok(id)
    }
}

impl<'m, M: PagedDecodeModel> SchedulerDriver for FuelPagedSchedulerDriver<'m, M> {
    type Id = SessionId;

    fn try_admit(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        temperature: f64,
        seed: Option<u64>,
        extras: SamplingExtras,
    ) -> Result<SessionId, AdmitError> {
        // See this struct's doc comment: admission here is optimistic, so
        // every `Err` is a structural rejection (empty prompt / zero
        // budget / params Fuel refuses), never a capacity one.
        self.check_bias_ids(&extras)?;
        let eos = self.eos_ids.clone();
        let admitted = if extras.is_default() {
            let strategy = self.strategy_for(temperature, seed);
            self.scheduler.add_session(prompt, strategy, eos, max_new)
        } else {
            let params = self.params_for(temperature, seed, &extras);
            self.scheduler
                .add_session_with_params(prompt, params, eos, max_new)
        };
        self.capture_if_asked(admitted, extras)
    }

    fn take_prompt_logprobs(&mut self, id: SessionId) -> Option<Vec<Option<f32>>> {
        self.scheduler.take_prompt_logprobs(id)
    }

    fn step(&mut self) -> Result<Vec<(SessionId, u32)>, String> {
        let report = self.scheduler.step_batched(self.max_batch);
        for (id, msg) in report.errored {
            self.errored.insert(id, msg);
        }
        // Same dedup-then-diff as `FuelSchedulerDriver::step` — see its doc
        // comment on `seen_counts` for why a plain `advanced` -> last-token
        // mapping would silently drop a freshly-prefilled session's first
        // token.
        let mut ids = report.advanced;
        ids.sort_by_key(|id| id.0);
        ids.dedup();
        let mut out = Vec::new();
        for id in ids {
            let new_tokens = self.scheduler.session_new_tokens(id).unwrap_or(&[]);
            let already_seen = self.seen_counts.get(&id).copied().unwrap_or(0);
            out.extend(new_tokens[already_seen..].iter().map(|&tok| (id, tok)));
            self.seen_counts.insert(id, new_tokens.len());
            self.collect_logprobs(id, already_seen);
        }
        Ok(out)
    }

    fn take_step_logprobs(&mut self) -> Vec<(SessionId, RawLogprob)> {
        std::mem::take(&mut self.fresh_logprobs)
    }

    fn is_eos(&self, token: u32) -> bool {
        self.eos_ids
            .as_ref()
            .is_some_and(|ids| ids.contains(&token))
    }

    fn reap_finished(&mut self) -> Vec<(SessionId, FinishOutcome)> {
        self.scheduler
            .reap_finished()
            .into_iter()
            .map(|(id, tokens)| {
                self.seen_counts.remove(&id);
                let logprobs = self.logprobs.remove(&id).unwrap_or_default();
                if let Some(msg) = self.errored.remove(&id) {
                    return (id, FinishOutcome::Failed(msg));
                }
                let stop = match tokens.last() {
                    Some(t) if self.eos_ids.as_ref().is_some_and(|ids| ids.contains(t)) => {
                        StopReason::Eos
                    }
                    _ => StopReason::Budget,
                };
                (
                    id,
                    FinishOutcome::Completed {
                        tokens,
                        stop,
                        logprobs,
                    },
                )
            })
            .collect()
    }

    fn has_active_sessions(&self) -> bool {
        // `PagedSessionScheduler` has no `is_all_finished` of its own (unlike
        // `SessionScheduler`) — `session_infos()` exposes each session's
        // `phase`, which is the same field `is_all_finished` reads, so this
        // is the equivalent query, "vacuously true when empty" included
        // (an empty iterator's `all` is `true`).
        !self
            .scheduler
            .session_infos()
            .iter()
            .all(|s| s.phase == SessionPhase::Finished)
    }

    /// Forwards to `PagedSessionScheduler::set_priority` ("higher goes
    /// first"; read only under `PagedSchedulePolicy::Priority`, which the
    /// serving path now runs: [`SERVING_SCHEDULE_POLICY`]. A driver built
    /// with `AdmissionOrder` records the value and ignores it). The only
    /// `SchedulerDriver` with a real priority concept, as of this writing.
    fn set_priority(&mut self, id: SessionId, priority: i32) -> Result<(), String> {
        self.scheduler
            .set_priority(id, priority)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fuel::lazy::LayerWeights;
    use fuel_model_llama::{LlamaConfig, LlamaModel, LlamaWeights};
    use std::sync::Arc;

    // Identical to `scheduler_driver.rs`'s own copy (same seeded PRNG) — see
    // that module's comment for why this is kept local rather than shared.
    fn tiny_cfg() -> LlamaConfig {
        LlamaConfig {
            vocab_size: 16,
            dim: 8,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 4,
            ffn_dim: 16,
            norm_eps: 1e-5,
            rope_base: 10000.0,
        }
    }

    fn tiny_weights(cfg: &LlamaConfig, seed: u32) -> LlamaWeights {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((s >> 16) as u16 as f32 / 65535.0 - 0.5) * 0.1
        };
        let mut vec_of =
            |n: usize| -> Arc<[f32]> { Arc::from((0..n).map(|_| next()).collect::<Vec<_>>()) };
        let kv = cfg.n_kv_heads * cfg.head_dim;
        LlamaWeights {
            instance: fuel::decode_shape::ModelInstanceId::next(),
            token_embedding: vec_of(cfg.vocab_size * cfg.dim),
            layers: (0..cfg.n_layers)
                .map(|_| LayerWeights {
                    attn_q: vec_of(cfg.dim * cfg.dim).into(),
                    attn_q_bias: None,
                    attn_k: vec_of(cfg.dim * kv).into(),
                    attn_k_bias: None,
                    attn_v: vec_of(cfg.dim * kv).into(),
                    attn_v_bias: None,
                    attn_o: vec_of(cfg.dim * cfg.dim).into(),
                    ffn_gate: vec_of(cfg.dim * cfg.ffn_dim).into(),
                    ffn_up: vec_of(cfg.dim * cfg.ffn_dim).into(),
                    ffn_down: vec_of(cfg.ffn_dim * cfg.dim).into(),
                    attn_norm_gain: Arc::from(vec![1.0; cfg.dim]),
                    ffn_norm_gain: Arc::from(vec![1.0; cfg.dim]),
                })
                .collect(),
            final_norm_gain: Arc::from(vec![1.0; cfg.dim]),
            output: vec_of(cfg.dim * cfg.vocab_size).into(),
        }
    }

    /// [`tiny_model`]'s weights with every projection matrix stored as bf16 (the embedding and the norm gains stay
    /// f32), the shape the stock loader gives a bf16 checkpoint (`LIGHTBULB_SERVING_PRECISION=bf16`).
    fn tiny_bf16_model(seed: u32) -> LlamaModel {
        use fuel::lazy::WeightStorage;
        let cfg = tiny_cfg();
        let mut w = tiny_weights(&cfg, seed);
        let bf16 = |ws: &WeightStorage| match ws {
            WeightStorage::F32(a) => WeightStorage::BF16(Arc::from(
                a.iter()
                    .map(|&v| half::bf16::from_f32(v))
                    .collect::<Vec<_>>(),
            )),
            other => other.clone(),
        };
        for l in &mut w.layers {
            for m in [
                &mut l.attn_q,
                &mut l.attn_k,
                &mut l.attn_v,
                &mut l.attn_o,
                &mut l.ffn_gate,
                &mut l.ffn_up,
                &mut l.ffn_down,
            ] {
                *m = bf16(m);
            }
        }
        w.output = bf16(&w.output);
        LlamaModel {
            config: cfg,
            weights: w,
        }
    }

    /// Greedy tokens of each prompt served together on `model` with a KV pool of `kv`.
    fn greedy_tokens(model: &LlamaModel, kv: fuel::DType, prompts: &[&[u32]]) -> Vec<Vec<u32>> {
        let mut d = FuelPagedSchedulerDriver::new(
            model,
            generous_budget(),
            kv,
            &Device::cpu(),
            PagedSchedulePolicy::AdmissionOrder,
            8,
            None,
        )
        .expect("the driver must build");
        let ids: Vec<SessionId> = prompts
            .iter()
            .map(|p| {
                d.try_admit(p, 12, 0.0, None, Default::default())
                    .expect("admitted")
            })
            .collect();
        let mut by_id: HashMap<SessionId, Vec<u32>> = HashMap::new();
        while d.has_active_sessions() {
            for (id, tok) in d.step().expect("step must not error") {
                by_id.entry(id).or_default().push(tok);
            }
        }
        ids.iter()
            .map(|id| by_id.remove(id).unwrap_or_default())
            .collect()
    }

    /// ROADMAP B19: the opt-in bf16 serving mode (bf16 projections, bf16 KV pool). These are its OWN goldens: the f32
    /// goldens do not apply, because bf16 weights run the promoted regime (an upcast at every mixed matmul, different
    /// accumulation). The frozen tokens below were captured on this tiny model on CPU; a change to them is a change
    /// in the bf16 numerics, to be read, not re-captured blindly.
    #[test]
    fn bf16_serving_emits_its_own_frozen_tokens_alone_and_batched() {
        use fuel::lazy::WeightStorage;
        let model = tiny_bf16_model(5);
        // The control: the projections really are bf16, so the equalities below are not the f32 path in disguise.
        assert!(matches!(
            model.weights.layers[0].attn_q,
            WeightStorage::BF16(_)
        ));
        assert!(matches!(model.weights.output, WeightStorage::BF16(_)));

        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6, 7];
        let alone = greedy_tokens(&model, fuel::DType::BF16, &[a]).remove(0);
        assert_eq!(
            alone,
            [5, 12, 12, 12, 12, 12, 12, 12, 12, 12, 8, 8],
            "bf16 golden"
        );
        let batched = greedy_tokens(&model, fuel::DType::BF16, &[a, b]);
        assert_eq!(batched[0], alone, "A batched with B");
        assert_ne!(
            batched[0], batched[1],
            "two prompts collapsed to one answer"
        );
    }

    fn tiny_model(seed: u32) -> LlamaModel {
        let cfg = tiny_cfg();
        LlamaModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg, seed),
        }
    }

    fn generous_budget() -> KvBudget {
        KvBudget {
            block_size: 16,
            num_blocks: 4096,
        }
    }

    fn driver(
        model: &LlamaModel,
        budget: KvBudget,
        eos_ids: Option<Vec<u32>>,
    ) -> FuelPagedSchedulerDriver<'_, LlamaModel> {
        FuelPagedSchedulerDriver::new(
            model,
            budget,
            fuel::DType::F32,
            &Device::cpu(),
            PagedSchedulePolicy::AdmissionOrder,
            1,
            eos_ids,
        )
        .expect("tiny model's uniform per-head KV must satisfy ModelDims::from_model")
    }

    /// The tokens one fresh driver generates for a single request: same model, same prompt, only
    /// `temperature` and `seed` vary.
    fn tokens_for(temperature: f64, seed: Option<u64>) -> Vec<u32> {
        tokens_with(temperature, seed, SamplingExtras::default())
    }

    /// [`tokens_for`] with `top_p` / penalty extras too.
    fn tokens_with(temperature: f64, seed: Option<u64>, extras: SamplingExtras) -> Vec<u32> {
        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);
        d.try_admit(&[1, 2, 3], 24, temperature, seed, extras)
            .expect("generous budget admits");
        let mut out = Vec::new();
        while d.has_active_sessions() {
            out.extend(
                d.step()
                    .expect("healthy session")
                    .into_iter()
                    .map(|(_, t)| t),
            );
        }
        out
    }

    /// Logprobs requested at admission come back from `reap_finished`, one per generated token, with `n`
    /// alternatives, and under greedy the chosen token is the top alternative. A session that did not ask gets
    /// none (the other arm: without it, an always-empty or always-filled implementation passes).
    #[test]
    fn logprobs_follow_the_session_that_asked_for_them() {
        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);
        let asked = SamplingExtras {
            logprobs: Some(3),
            ..SamplingExtras::default()
        };
        let with = d.try_admit(&[1, 2, 3], 4, 0.0, None, asked).unwrap();
        let without = d
            .try_admit(&[1, 2, 3], 4, 0.0, None, SamplingExtras::default())
            .unwrap();
        let mut done = Vec::new();
        while d.has_active_sessions() {
            d.step().expect("healthy sessions");
            done.extend(d.reap_finished());
        }
        done.extend(d.reap_finished());
        assert_eq!(done.len(), 2);
        for (id, outcome) in done {
            let FinishOutcome::Completed {
                tokens, logprobs, ..
            } = outcome
            else {
                panic!("session {id:?} must complete");
            };
            let generated = &tokens[3..];
            if id == with {
                assert_eq!(
                    logprobs.len(),
                    generated.len(),
                    "one entry per generated token"
                );
                for (lp, &tok) in logprobs.iter().zip(generated) {
                    assert_eq!(lp.top.len(), 3, "the requested number of alternatives");
                    assert_eq!(lp.top[0].0, tok, "greedy picks the most probable token");
                    assert!(lp.logprob <= 0.0 && (lp.logprob - lp.top[0].1).abs() < 1e-5);
                }
            } else {
                assert_eq!(id, without);
                assert!(
                    logprobs.is_empty(),
                    "a session that did not ask records none"
                );
            }
        }
    }

    /// The logprob of token `next` right after `prefix`, from a separate session that generates one token and lists
    /// every token (the vocabulary is 16): the reference a prompt score is checked against.
    fn reference_logprob(model: &LlamaModel, prefix: &[u32], next: u32) -> f32 {
        let mut r = driver(model, generous_budget(), None);
        let all = SamplingExtras {
            logprobs: Some(16),
            ..SamplingExtras::default()
        };
        let id = r.try_admit(prefix, 1, 0.0, None, all).unwrap();
        r.step().expect("healthy session");
        let kept = r
            .reap_finished()
            .into_iter()
            .find_map(|(i, o)| match o {
                FinishOutcome::Completed { logprobs, .. } if i == id => Some(logprobs),
                _ => None,
            })
            .expect("the reference completes");
        kept[0]
            .top
            .iter()
            .find(|(t, _)| *t == next)
            .expect("every token is listed")
            .1
    }

    /// `SamplingExtras::prompt_logprobs` scores each prompt token given the ones before it: `n` entries for an
    /// `n`-token prompt, entry 0 `None`, the rest finite and not positive; a session that did not ask gets
    /// nothing. Each entry also equals the logprob a SEPARATE session reports for that token at the end of the
    /// shorter prompt (greedy, every token listed: the vocabulary is 16), so the numbers come from the model and
    /// not from the plumbing.
    #[test]
    fn prompt_logprobs_score_each_prompt_token_given_the_ones_before_it() {
        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);
        let ask = SamplingExtras {
            prompt_logprobs: true,
            ..SamplingExtras::default()
        };
        let with = d.try_admit(&[1, 2, 3], 2, 0.0, None, ask).unwrap();
        let without = d
            .try_admit(&[1, 2, 3], 2, 0.0, None, SamplingExtras::default())
            .unwrap();
        d.step().expect("healthy sessions");
        let scores = d
            .take_prompt_logprobs(with)
            .expect("the asking session has scores");
        assert!(
            d.take_prompt_logprobs(without).is_none(),
            "a session that did not ask has none"
        );
        assert_eq!(scores.len(), 3, "one entry per prompt token");
        assert_eq!(scores[0], None, "nothing precedes the first token");
        assert!(
            scores[1..]
                .iter()
                .all(|s| s.is_some_and(|p| p.is_finite() && p <= 0.0)),
            "{scores:?}"
        );

        for (i, next) in [(1usize, 2u32), (2, 3)] {
            let want = reference_logprob(&model, &[1, 2, 3][..i], next);
            let got = scores[i].unwrap();
            assert!(
                (got - want).abs() < 1e-4,
                "token {i}: scored {got}, reference {want}"
            );
        }
    }

    /// What streaming reads: after each `step`, `take_step_logprobs` yields one entry per token that step returned
    /// for a session that asked (the same ones `reap_finished` later reports), in token order, and none for a
    /// session that did not; a second call right after returns nothing (it drains).
    #[test]
    fn take_step_logprobs_yields_one_entry_per_streamed_token_of_the_session_that_asked() {
        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);
        let asked = SamplingExtras {
            logprobs: Some(2),
            ..SamplingExtras::default()
        };
        let with = d.try_admit(&[1, 2, 3], 4, 0.0, None, asked).unwrap();
        let without = d
            .try_admit(&[1, 2, 3], 4, 0.0, None, SamplingExtras::default())
            .unwrap();

        let mut streamed: Vec<u32> = Vec::new();
        let mut entries: Vec<RawLogprob> = Vec::new();
        while d.has_active_sessions() {
            let tokens = d.step().expect("healthy sessions");
            streamed.extend(tokens.iter().filter(|(id, _)| *id == with).map(|(_, t)| *t));
            let fresh = d.take_step_logprobs();
            assert!(
                fresh.iter().all(|(id, _)| *id == with),
                "an entry for a session that did not ask: {fresh:?}"
            );
            entries.extend(fresh.into_iter().map(|(_, lp)| lp));
            assert!(d.take_step_logprobs().is_empty(), "the first call drains");
        }
        assert_eq!(streamed.len(), 4);
        assert_eq!(
            entries.len(),
            streamed.len(),
            "one entry per streamed token"
        );
        for (lp, tok) in entries.iter().zip(&streamed) {
            assert_eq!(
                lp.top[0].0, *tok,
                "greedy: the streamed token is the top alternative"
            );
        }

        let reaped = d.reap_finished();
        let kept = reaped
            .into_iter()
            .find_map(|(id, o)| match o {
                FinishOutcome::Completed { logprobs, .. } if id == with => Some(logprobs),
                _ => None,
            })
            .expect("the asking session completes");
        assert_eq!(
            kept, entries,
            "streaming and the final result see the same entries"
        );
        assert_ne!(with, without);
    }

    /// A request `seed` reaches the sampler: the same seed reproduces the same tokens, and (positive control,
    /// same model, prompt and temperature) other seeds do not all collapse onto it. Without the plumbing both
    /// arms would use the driver's counter and the second assertion fails.
    #[test]
    fn a_request_seed_reproduces_and_distinguishes_sampled_output() {
        let a = tokens_for(1.0, Some(7));
        assert_eq!(a.len(), 24, "the control run must generate its full budget");
        assert_eq!(a, tokens_for(1.0, Some(7)), "same seed must reproduce");
        assert!(
            (100..108).any(|other| tokens_for(1.0, Some(other)) != a),
            "eight other seeds all matched seed 7's 24 tokens: the seed is not reaching the sampler"
        );
    }

    /// `top_p` reaches the sampler. A nucleus so small it keeps only the most probable token makes sampling
    /// collapse onto the greedy answer, whatever the seed. Positive control: without `top_p` the same seeds do
    /// NOT all land on greedy, so the equality below is the extras' doing and not a coincidence of the tiny model.
    #[test]
    fn top_p_narrows_sampled_output_to_the_greedy_token() {
        let greedy = tokens_for(0.0, None);
        let narrow = SamplingExtras {
            top_p: Some(1e-6),
            ..SamplingExtras::default()
        };
        assert!(
            (1..9).any(|s| tokens_for(1.0, Some(s)) != greedy),
            "control: unrestricted sampling must differ from greedy for some seed"
        );
        for s in 1..9 {
            assert_eq!(
                tokens_with(1.0, Some(s), narrow.clone()),
                greedy,
                "top_p=1e-6 must reduce seed {s} to the greedy tokens"
            );
        }
    }

    /// A frequency penalty reaches the sampler: a huge one changes the greedy continuation of a tiny model that
    /// repeats itself. The control (no extras) is the plain run it is compared with.
    #[test]
    fn a_frequency_penalty_changes_greedy_output() {
        let plain = tokens_for(0.0, None);
        let penalised = tokens_with(
            0.0,
            None,
            SamplingExtras {
                frequency_penalty: 2.0,
                ..SamplingExtras::default()
            },
        );
        assert_ne!(plain, penalised, "frequency_penalty=2 had no effect");
        let presence = tokens_with(
            0.0,
            None,
            SamplingExtras {
                presence_penalty: 2.0,
                ..SamplingExtras::default()
            },
        );
        assert_ne!(plain, presence, "presence_penalty=2 had no effect");
    }

    /// Params Fuel refuses come back as a structural rejection, not a panic or a silent default.
    #[test]
    fn invalid_extras_are_rejected_at_admission() {
        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);
        let bad = SamplingExtras {
            top_p: Some(2.0),
            ..SamplingExtras::default()
        };
        assert!(matches!(
            d.try_admit(&[1, 2, 3], 4, 1.0, None, bad),
            Err(AdmitError::Rejected(_))
        ));
    }

    /// A `logit_bias` reaches Fuel: +100 on a token that greedy would not pick makes every step pick it, -100 on
    /// the token greedy picks first removes it, and an id outside the 16-token vocabulary is a rejection at
    /// admission (so the API can answer 400 before any output).
    #[test]
    fn logit_bias_steers_greedy_and_an_unknown_id_is_rejected() {
        let plain = tokens_for(0.0, None);
        let other = (plain[0] + 1) % 16;
        let boosted = tokens_with(
            0.0,
            None,
            SamplingExtras {
                logit_bias: vec![(other, 100.0)],
                ..SamplingExtras::default()
            },
        );
        assert!(
            boosted.iter().all(|t| *t == other),
            "+100 on {other} must win every step: {boosted:?}"
        );
        assert_ne!(
            plain, boosted,
            "the control must differ from the biased run"
        );
        let banned = tokens_with(
            0.0,
            None,
            SamplingExtras {
                logit_bias: vec![(plain[0], -100.0)],
                ..SamplingExtras::default()
            },
        );
        assert_ne!(
            banned[0], plain[0],
            "-100 must remove the token greedy picked"
        );

        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);
        d.set_vocab_limit(16);
        let outside = SamplingExtras {
            logit_bias: vec![(16, 1.0)],
            ..SamplingExtras::default()
        };
        assert!(matches!(
            d.try_admit(&[1, 2, 3], 4, 0.0, None, outside),
            Err(AdmitError::Rejected(_))
        ));
    }

    /// Greedy has nothing random to seed, so a seed must not change it.
    #[test]
    fn a_seed_does_not_change_greedy_output() {
        assert_eq!(tokens_for(0.0, Some(1)), tokens_for(0.0, Some(2)));
        assert_eq!(tokens_for(0.0, Some(1)), tokens_for(0.0, None));
    }

    #[test]
    fn admits_a_session_and_step_emits_every_token_exactly_once_until_budget() {
        let model = tiny_model(1);
        let mut d = driver(&model, generous_budget(), None);

        let id = d
            .try_admit(&[1, 2, 3], 3, 0.0, None, Default::default())
            .expect("must admit: capacity is generous");
        assert!(d.has_active_sessions());

        let mut emitted = Vec::new();
        while d.has_active_sessions() {
            let advanced = d.step().expect("step must not error on a healthy session");
            assert!(
                !advanced.is_empty(),
                "a session is still active but step() emitted nothing this tick"
            );
            emitted.extend(advanced);
        }
        assert_eq!(
            emitted.len(),
            3,
            "max_new=3 must yield exactly 3 emitted tokens, got {emitted:?}"
        );
        assert!(emitted.iter().all(|(eid, _)| *eid == id));

        let reaped = d.reap_finished();
        assert_eq!(reaped.len(), 1);
        let (reaped_id, outcome) = &reaped[0];
        assert_eq!(*reaped_id, id);
        match outcome {
            FinishOutcome::Completed { tokens, stop, .. } => {
                assert_eq!(
                    *stop,
                    StopReason::Budget,
                    "no eos_id was set; must stop on budget"
                );
                assert_eq!(tokens.len(), 6);
                let generated: Vec<u32> = tokens[3..].to_vec();
                let via_step: Vec<u32> = emitted.iter().map(|(_, tok)| *tok).collect();
                assert_eq!(
                    generated, via_step,
                    "reap_finished's generated tail must match step()'s emitted \
                     tokens exactly, in order"
                );
            }
            FinishOutcome::Failed(e) => {
                panic!("session must not fail on a healthy tiny model: {e}")
            }
        }
        assert!(!d.has_active_sessions(), "the only session was just reaped");
    }

    /// The real behavioral divergence from `FuelSchedulerDriver`, proven
    /// rather than asserted in a doc comment: a session that cannot fit in
    /// the pool is still ADMITTED (no `NoCapacity`), then fails during
    /// `step`'s prefill, surfacing as `FinishOutcome::Failed` — never a
    /// silent empty completion, and never panics.
    #[test]
    fn a_session_too_large_for_the_pool_is_admitted_then_fails_at_step_not_at_admission() {
        let model = tiny_model(4);
        // One block of 4 tokens total pool capacity; a 5-token prompt alone
        // already exceeds it, so prefill must exhaust the pool.
        let tight = KvBudget {
            block_size: 4,
            num_blocks: 1,
        };
        let mut d = driver(&model, tight, None);

        let id = d
            .try_admit(&[1, 2, 3, 4, 5], 1, 0.0, None, Default::default())
            .expect(
                "optimistic admission must accept a structurally valid prompt regardless of fit",
            );

        // Drive until the oversized session finishes (with an error) rather
        // than asserting a fixed tick count.
        let mut ticks = 0;
        while d.has_active_sessions() && ticks < 10 {
            let _ = d.step().expect("step() itself must not error");
            ticks += 1;
        }
        assert!(
            ticks < 10,
            "the oversized session must finish (with an error) within a few ticks, not hang"
        );

        let reaped = d.reap_finished();
        assert_eq!(reaped.len(), 1);
        let (reaped_id, outcome) = &reaped[0];
        assert_eq!(*reaped_id, id);
        assert!(
            matches!(outcome, FinishOutcome::Failed(_)),
            "a session that cannot fit must reap as Failed, not a silent empty Completed"
        );
    }

    #[test]
    fn try_admit_rejects_a_structurally_invalid_request() {
        let model = tiny_model(2);
        let mut d = driver(&model, generous_budget(), None);
        let zero_budget = d.try_admit(&[1, 2, 3], 0, 0.0, None, Default::default());
        assert!(
            matches!(zero_budget, Err(AdmitError::Rejected(_))),
            "zero max_new must be a permanent rejection — got {zero_budget:?}",
        );
    }

    #[test]
    fn reap_finished_reports_eos_when_the_last_token_matches_eos_id() {
        let model = tiny_model(3);

        let mut probe = driver(&model, generous_budget(), None);
        probe
            .try_admit(&[1, 2, 3], 1, 0.0, None, Default::default())
            .expect("probe admission must fit");
        let advanced = probe.step().expect("probe step must not error");
        let [(_, discovered_token)] = advanced[..] else {
            panic!(
                "expected exactly one token from the probe's single active \
                 session, got {advanced:?}"
            )
        };

        let mut d = driver(&model, generous_budget(), Some(vec![discovered_token]));
        let id = d
            .try_admit(&[1, 2, 3], 10, 0.0, None, Default::default())
            .expect("admission must fit");
        d.step().expect("step must not error");
        let reaped = d.reap_finished();
        assert_eq!(
            reaped.len(),
            1,
            "eos_id matching the first sampled token must finish in one step"
        );
        let (reaped_id, outcome) = &reaped[0];
        assert_eq!(*reaped_id, id);
        match outcome {
            FinishOutcome::Completed { stop, .. } => {
                assert_eq!(
                    *stop,
                    StopReason::Eos,
                    "last token matched eos_id; must report Eos"
                );
            }
            FinishOutcome::Failed(e) => {
                panic!("session must not fail on a healthy tiny model: {e}")
            }
        }
    }

    /// Proves `step_batched` (always used, even at `max_batch=1`) behaves
    /// identically to serial decode for TWO concurrent sessions sharing the
    /// same position — the real throughput path this driver exists to use,
    /// not just the single-session case every other test here exercises.
    /// Within a tick the scheduler serves the higher-priority session first
    /// even though it was admitted second, under the serving policy; under
    /// `AdmissionOrder` (contrast arm, the old production setting) the earlier
    /// admission is first and the priority is ignored. Reads the scheduler's
    /// own `advanced` order (the driver's `step` re-sorts by id, which would
    /// hide it). Pins [`SERVING_SCHEDULE_POLICY`] to behaviour, not to a name.
    #[test]
    fn serving_policy_serves_a_later_higher_priority_session_first_within_a_tick() {
        let first_served = |policy: PagedSchedulePolicy| {
            let model = tiny_model(7);
            let mut d = FuelPagedSchedulerDriver::new(
                &model,
                generous_budget(),
                fuel::DType::F32,
                &Device::cpu(),
                policy,
                1,
                None,
            )
            .expect("tiny model must build");
            let low = d
                .try_admit(&[1, 2, 3], 4, 0.0, None, Default::default())
                .expect("low admits");
            let high = d
                .try_admit(&[4, 5, 6], 4, 0.0, None, Default::default())
                .expect("high admits");
            d.set_priority(low, 0).unwrap();
            d.set_priority(high, 10).unwrap();
            let report = d.scheduler.step_batched(1);
            let who = *report
                .advanced
                .first()
                .expect("the first tick must advance a session");
            (who, low, high)
        };

        let (who, _low, high) = first_served(SERVING_SCHEDULE_POLICY);
        assert_eq!(who, high, "serving policy must honour priority");

        let (who, low, _high) = first_served(PagedSchedulePolicy::AdmissionOrder);
        assert_eq!(who, low, "contrast arm: admission order ignores priority");
    }

    /// Every session's generated tokens, by admission order, from one driver run over `prompts` (greedy, 12 new
    /// tokens each, up to 8 sessions per step).
    fn batched_tokens(prompts: &[&[u32]]) -> Vec<Vec<u32>> {
        batched_tokens_with(prompts, 0.0, |_| None)
    }

    /// [`batched_tokens`] at `temperature`, session `i` seeded with `seed_for(i)`.
    fn batched_tokens_with(
        prompts: &[&[u32]],
        temperature: f64,
        seed_for: impl Fn(usize) -> Option<u64>,
    ) -> Vec<Vec<u32>> {
        let model = tiny_model(5);
        let mut d = FuelPagedSchedulerDriver::new(
            &model,
            generous_budget(),
            fuel::DType::F32,
            &Device::cpu(),
            PagedSchedulePolicy::AdmissionOrder,
            8,
            None,
        )
        .expect("tiny model must build");
        let ids: Vec<SessionId> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                d.try_admit(p, 12, temperature, seed_for(i), Default::default())
                    .expect("generous budget admits")
            })
            .collect();
        let mut by_id: HashMap<SessionId, Vec<u32>> = HashMap::new();
        while d.has_active_sessions() {
            for (id, tok) in d.step().expect("step must not error") {
                by_id.entry(id).or_default().push(tok);
            }
        }
        ids.iter()
            .map(|id| by_id.remove(id).unwrap_or_default())
            .collect()
    }

    /// Batch isolation and cross-batch-size consistency (re-derived from the deleted
    /// `enhanced_correctness_tests.rs`, ROADMAP C2): a session's greedy tokens are the same alone, batched with
    /// one other, and batched with three, and different prompts do not collapse to one answer (the control: a
    /// driver that returned one session's tokens for all would pass the equalities).
    #[test]
    fn a_session_emits_the_same_tokens_alone_and_batched_with_others() {
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6, 7];
        let c: &[u32] = &[9, 9];
        let d: &[u32] = &[3, 1, 4, 1, 5];

        let alone = batched_tokens(&[a]).remove(0);
        assert_eq!(alone.len(), 12, "the session must generate its budget");
        assert_eq!(batched_tokens(&[a, b])[0], alone, "A batched with B");
        assert_eq!(batched_tokens(&[b, a])[1], alone, "A batched after B");
        assert_eq!(
            batched_tokens(&[a, b, c, d])[0],
            alone,
            "A batched with three others"
        );

        let all = batched_tokens(&[a, b, c, d]);
        assert_ne!(
            all[0], all[1],
            "two different prompts produced one answer: the equalities above would be vacuous"
        );
    }

    /// The sampled counterpart: with a request seed, a session's sampled tokens do not depend on what shares its
    /// batch (each session owns its RNG stream), a different seed gives different tokens (so the equality is not
    /// a constant).
    #[test]
    fn a_seeded_session_samples_the_same_tokens_alone_and_batched() {
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6, 7];
        let seed_a = |i: usize| (i == 0).then_some(7u64);

        let alone = batched_tokens_with(&[a], 1.0, seed_a).remove(0);
        let with_b = batched_tokens_with(&[a, b], 1.0, seed_a);
        assert_eq!(with_b[0], alone, "A seeded, batched with an unseeded B");
        let seeded_b = batched_tokens_with(&[a, b], 1.0, |i| Some(7 + i as u64));
        assert_eq!(seeded_b[0], alone, "A seeded, batched with a seeded B");

        let other_seed = batched_tokens_with(&[a], 1.0, |_| Some(8)).remove(0);
        assert_ne!(
            other_seed, alone,
            "seeds 7 and 8 sampled the same 12 tokens: the equalities above would be vacuous"
        );
    }

    /// Greedy tokens per session from one driver run. Each entry is `(prompt, max_new, join)`:
    /// the session is admitted after `join` steps have run. Results are in entry order.
    fn ragged_tokens(sessions: &[(&[u32], usize, usize)]) -> Vec<Vec<u32>> {
        let model = tiny_model(5);
        let mut d = FuelPagedSchedulerDriver::new(
            &model,
            generous_budget(),
            fuel::DType::F32,
            &Device::cpu(),
            PagedSchedulePolicy::AdmissionOrder,
            8,
            None,
        )
        .expect("tiny model must build");
        let mut ids: Vec<Option<SessionId>> = vec![None; sessions.len()];
        let mut by_id: HashMap<SessionId, Vec<u32>> = HashMap::new();
        let mut steps = 0;
        while ids.iter().any(Option::is_none) || d.has_active_sessions() {
            for (slot, &(prompt, max_new, join)) in ids.iter_mut().zip(sessions) {
                if slot.is_none() && join <= steps {
                    *slot = Some(
                        d.try_admit(prompt, max_new, 0.0, None, Default::default())
                            .expect("generous budget admits"),
                    );
                }
            }
            for (id, tok) in d.step().expect("step must not error") {
                by_id.entry(id).or_default().push(tok);
            }
            steps += 1;
        }
        ids.into_iter()
            .map(|id| {
                by_id
                    .remove(&id.expect("every session was admitted"))
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Ragged batches (ROADMAP C2): prompts on both sides of the 16-slot KV block boundary, a
    /// different token budget each, and one session joining after the others have started. Every
    /// session emits what it emits alone, so a neighbour's length, finishing or arrival changes
    /// nothing.
    #[test]
    fn ragged_sessions_emit_what_they_emit_alone() {
        let prompts: Vec<Vec<u32>> = [1usize, 15, 16, 17, 40]
            .iter()
            .map(|&n| (0..n).map(|i| ((i * 7 + n) % 16) as u32).collect())
            .collect();
        let sessions: [(&[u32], usize, usize); 5] = [
            (&prompts[0], 20, 0),
            (&prompts[1], 3, 0),
            (&prompts[2], 12, 0),
            (&prompts[3], 7, 0),
            (&prompts[4], 9, 5),
        ];

        let together = ragged_tokens(&sessions);
        for (i, &(prompt, max_new, _)) in sessions.iter().enumerate() {
            let alone = ragged_tokens(&[(prompt, max_new, 0)]).remove(0);
            assert_eq!(alone.len(), max_new, "session {i} must generate its budget");
            assert_eq!(together[i], alone, "session {i} (prompt {})", prompt.len());
        }
        // Control: the equalities mean something only if different prompts get different answers.
        assert_ne!(
            together[0][..3],
            together[1][..3],
            "different prompts produced one answer: the equalities above would be vacuous"
        );
    }

    #[test]
    fn two_concurrent_sessions_each_emit_their_own_tokens_under_batching() {
        let model = tiny_model(5);
        let mut d = FuelPagedSchedulerDriver::new(
            &model,
            generous_budget(),
            fuel::DType::F32,
            &Device::cpu(),
            PagedSchedulePolicy::AdmissionOrder,
            8,
            None,
        )
        .expect("tiny model must build");

        let id_a = d
            .try_admit(&[1, 2, 3], 2, 0.0, None, Default::default())
            .expect("a must admit");
        let id_b = d
            .try_admit(&[4, 5, 6], 2, 0.0, None, Default::default())
            .expect("b must admit");
        assert_ne!(id_a, id_b);

        let mut emitted: HashMap<SessionId, usize> = HashMap::new();
        while d.has_active_sessions() {
            for (id, _) in d.step().expect("step must not error") {
                *emitted.entry(id).or_insert(0) += 1;
            }
        }
        assert_eq!(emitted.get(&id_a).copied().unwrap_or(0), 2);
        assert_eq!(emitted.get(&id_b).copied().unwrap_or(0), 2);

        let reaped = d.reap_finished();
        assert_eq!(reaped.len(), 2);
        for (id, outcome) in reaped {
            match outcome {
                FinishOutcome::Completed { tokens, .. } => {
                    assert_eq!(tokens.len(), 5, "session {id:?}: prompt(3)+max_new(2)");
                }
                FinishOutcome::Failed(e) => panic!("session {id:?} must not fail: {e}"),
            }
        }
    }
}

/// ROADMAP C2 on a real checkpoint: a session's greedy tokens are the same alone
/// and batched with others of other lengths, one of them joining late.
///
/// Reads a llama or qwen3 GGUF from `LIGHTBULB_GGUF`; without it the test skips,
/// or fails when `LIGHTBULB_REQUIRE_MODEL` is on. Run it in release:
///
/// ```text
/// LIGHTBULB_GGUF=<.gguf> cargo test --release --lib real_checkpoint_batching -- --nocapture
/// ```
#[cfg(test)]
mod real_checkpoint_batching {
    use super::*;
    use crate::engine::scheduled_runner::SchedulerDriver;

    const MAX_NEW: usize = 16;

    /// Greedy tokens per session from one driver. Session `i` is admitted after
    /// `join` steps have run.
    fn run<M: PagedDecodeModel>(
        model: &M,
        device: &Device,
        sessions: &[(&[u32], usize)],
    ) -> Vec<Vec<u32>> {
        let mut d = FuelPagedSchedulerDriver::new(
            model,
            KvBudget {
                block_size: 16,
                num_blocks: 64,
            },
            fuel::DType::F32,
            device,
            SERVING_SCHEDULE_POLICY,
            8,
            None,
        )
        .expect("the driver must build");
        let mut ids: Vec<Option<SessionId>> = vec![None; sessions.len()];
        let mut by_id: HashMap<SessionId, Vec<u32>> = HashMap::new();
        let mut steps = 0;
        while ids.iter().any(Option::is_none) || d.has_active_sessions() {
            for (slot, &(prompt, join)) in ids.iter_mut().zip(sessions) {
                if slot.is_none() && join <= steps {
                    let admitted = d.try_admit(prompt, MAX_NEW, 0.0, None, Default::default());
                    *slot = Some(admitted.unwrap_or_else(|_| panic!("admission must fit")));
                }
            }
            for (id, tok) in d.step().expect("step must not error") {
                by_id.entry(id).or_default().push(tok);
            }
            steps += 1;
        }
        ids.into_iter()
            .map(|id| {
                by_id
                    .remove(&id.expect("every session was admitted"))
                    .unwrap_or_default()
            })
            .collect()
    }

    fn check<M: PagedDecodeModel>(model: &M, encode: impl Fn(&str) -> Vec<u32>) {
        let device = crate::model_fuel::device::try_select().expect("a device");
        let prompts = [
            encode("The capital of France is"),
            encode("def fibonacci(n):"),
            encode(&"The quick brown fox jumps over the lazy dog. ".repeat(4)),
        ];
        let joins = [0usize, 0, 3];
        let sessions: Vec<(&[u32], usize)> = prompts
            .iter()
            .zip(joins)
            .map(|(p, join)| (p.as_slice(), join))
            .collect();

        let together = run(model, &device, &sessions);
        for (i, &(prompt, _)) in sessions.iter().enumerate() {
            let alone = run(model, &device, &[(prompt, 0)]).remove(0);
            println!(
                "session {i} ({} prompt tokens): alone {alone:?}",
                prompt.len()
            );
            assert_eq!(alone.len(), MAX_NEW, "session {i} must generate its budget");
            assert_eq!(together[i], alone, "session {i} batched differs from alone");
        }
        assert_ne!(
            together[0], together[1],
            "two different prompts produced one answer: the equalities above would be vacuous"
        );
    }

    #[test]
    fn real_checkpoint_sessions_emit_what_they_emit_alone() {
        let Some(path) = std::env::var_os("LIGHTBULB_GGUF")
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
        else {
            crate::test_notice::skip_unless_required(
                "LIGHTBULB_REQUIRE_MODEL",
                "no GGUF checkpoint: set LIGHTBULB_GGUF to a llama or qwen3 .gguf file",
            );
            return;
        };
        match crate::model_fuel::loader_gguf_qwen3::load_quantized_qwen3_gguf(&path) {
            Ok(m) => check(&m.model, |text| {
                m.tokenizer
                    .encode(text, true)
                    .expect("encode")
                    .get_ids()
                    .to_vec()
            }),
            Err(qwen3) => {
                let m = crate::model_fuel::loader_gguf::load_quantized_llama_gguf(&path)
                    .unwrap_or_else(|llama| panic!("not qwen3 ({qwen3}) or llama ({llama})"));
                check(&m.model, |text| {
                    m.tokenizer
                        .encode(text, true)
                        .expect("encode")
                        .get_ids()
                        .to_vec()
                });
            }
        }
    }
}

/// BENCH (an `#[ignore]`d test, because it needs a crate-private type and a
/// checkpoint): the per-step cost of the scheduler driver the server runs,
/// `FuelPagedSchedulerDriver::step()`, with none of the runner/queue/HTTP layers.
///
/// Measured 2026-11-05, Qwen3-0.6B Q8_0, RTX 4070 Laptop, release, 61-token prompt,
/// 6 new tokens: cuda:0 prefill step 247 s then ~3.7 s/decode step; cpu prefill
/// step 169 s then ~2.5 s/decode step. The same model through
/// `forward_with_kv_context_persistent` alone (examples/decode_step_bench.rs) is
/// ~0.10 s/step on cuda:0 and ~0.25 s/step on cpu.
///
/// ```text
/// LB_GGUF=<qwen3 .gguf> LIGHTBULB_DEVICE=cuda:0 cargo test --release ///   --features fuel-cuda --lib bench_served_driver_steps -- --ignored --nocapture
/// ```
/// GPU runs go through `fuel/scripts/gpu-run.ps1 -Project lightbulb`.
#[cfg(test)]
mod bench_served_driver_steps {
    use super::*;
    use crate::engine::scheduled_runner::SchedulerDriver;

    #[test]
    #[ignore = "bench: needs LB_GGUF (a qwen3 GGUF); prints per-step timings"]
    fn bench_served_driver_steps() {
        let path = std::env::var("LB_GGUF").expect("LB_GGUF");
        let loaded = crate::model_fuel::loader_gguf_qwen3::load_quantized_qwen3_gguf(
            std::path::Path::new(&path),
        )
        .unwrap();
        let device = crate::model_fuel::device::try_select().unwrap();
        println!("driver device = {device:?}");
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(6);
        let ids: Vec<u32> = loaded
            .tokenizer
            .encode(text, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut d = FuelPagedSchedulerDriver::new(
            &loaded.model,
            KvBudget {
                block_size: 16,
                num_blocks: 64,
            },
            fuel::DType::F32,
            &device,
            SERVING_SCHEDULE_POLICY,
            1,
            None,
        )
        .unwrap();
        if d.try_admit(&ids, 6, 0.0, None, Default::default()).is_err() {
            panic!("the driver refused to admit the bench prompt");
        }
        let mut i = 0;
        while d.has_active_sessions() {
            let t = std::time::Instant::now();
            let adv = d.step().unwrap();
            println!("served step {i}: {:?} emitted {}", t.elapsed(), adv.len());
            i += 1;
        }
    }
}
