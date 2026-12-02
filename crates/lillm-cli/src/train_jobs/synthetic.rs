use std::path::Path;

use lillm_core::config::ModelConfig;
use lillm_core::registry::training_flops;
use lillm_data::units::TokenCount;
use lillm_inference::generation::{
    GenerationConfig, GenerationEvent, Generator, PrefixMode, StopReason,
};
use lillm_inference::sampling::SamplingConfig;
use lillm_telemetry::events::{EventKind, LifecyclePayload};
use lillm_train::checkpoint::Manifest;
use lillm_train::synthetic::{
    self, CaseId, DepthEvidence, DepthSupport, Example, Scores, Split, Verdict,
};
use lillm_train::worker::WorkerError;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::reporting::Attempt;
use super::{Result, invalid};

// ModelConfig caps inference recurrence at 64; keep dry runs bounded before
// reading the checkpoint. Three tokens suffice even at byte-token granularity.
const MAX_LOOP_COUNT: u32 = 64;
const MIN_NEW_TOKENS: usize = 3;
const MAX_NEW_TOKENS: usize = 16;
// Bound each case's log entry even if a tokenizer can emit very long pieces.
const MAX_COMPLETION_PREVIEW_BYTES: usize = 64;

#[derive(Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Recipe {
    loop_counts: Vec<u32>,
    max_new_tokens: usize,
    seed: u64,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            loop_counts: Vec::new(),
            max_new_tokens: 4,
            seed: 0x4c49_4c53_594e_01ff,
        }
    }
}

impl Recipe {
    pub(super) fn validate(&self) -> Result<()> {
        if !(MIN_NEW_TOKENS..=MAX_NEW_TOKENS).contains(&self.max_new_tokens) {
            return Err(invalid("synthetic max_new_tokens must be in 3..=16"));
        }
        if self.loop_counts.first() == Some(&0)
            || self
                .loop_counts
                .last()
                .is_some_and(|&depth| depth > MAX_LOOP_COUNT)
            || self.loop_counts.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid(
                "synthetic loop_counts must be strictly increasing in 1..=64",
            ));
        }
        Ok(())
    }

    pub(super) fn loop_counts(&self) -> &[u32] {
        &self.loop_counts
    }

    pub(super) fn check_model(&self, model: &ModelConfig) -> Result<()> {
        match (model.recurrence(), self.loop_counts.last()) {
            (None, None) => Ok(()),
            (Some(recurrence), Some(&maximum)) if maximum <= recurrence.max_inference_loops => {
                Ok(())
            }
            (None, Some(_)) => Err(invalid(
                "synthetic loop_counts must be omitted for a dense checkpoint",
            )),
            (Some(_), None) => Err(invalid(
                "synthetic loop_counts must declare a sweep for a recurrent checkpoint",
            )),
            (Some(recurrence), Some(_)) => Err(invalid(format!(
                "synthetic loop_counts exceed this checkpoint's max_inference_loops ({})",
                recurrence.max_inference_loops,
            ))),
        }
    }

    fn sampling(&self) -> SamplingConfig {
        // Greedy selection consumes no RNG. Keep the common generation seed
        // explicit and independent of both frozen example streams.
        SamplingConfig {
            seed: self.seed,
            ..SamplingConfig::default()
        }
    }
}

#[tracing::instrument(level = "debug", skip_all, fields(checkpoint_id = %manifest.checkpoint_id), err)]
pub(super) fn run(
    attempt: &mut Attempt,
    generator: &Generator<'_>,
    checkpoint_path: &Path,
    manifest: &Manifest,
    recipe: &Recipe,
) -> Result<()> {
    attempt.permit()?;
    let evidence = synthetic::recorded_depth(checkpoint_path, manifest)?;
    let cancellation = attempt.ctx.cancellation_token();
    let report = sweep(
        generator,
        manifest.checkpoint_id,
        recipe,
        evidence,
        || attempt.permit(),
        || cancellation.is_cancelled(),
    )?;
    if cancellation.is_cancelled() {
        return Err(WorkerError::Stopped.into());
    }
    // Publish only a complete balanced sweep; the supervisor still settles all
    // completed or interrupted compute under the attempt's reservation.
    let mut event = LifecyclePayload::new("synthetic_evaluation_completed");
    event.provenance = Some(serde_json::to_value(report)?);
    attempt.event(EventKind::Lifecycle, &event)
}

#[derive(Serialize)]
struct SweepReport<'a> {
    checkpoint_id: Uuid,
    native_checkpoint_digest: &'a str,
    tokenizer_digest: &'a str,
    suite_version: u32,
    split: Split,
    held_out_seed: u64,
    development_seed: u64,
    answer_policy: &'static str,
    completion_policy: &'static str,
    baseline_policy: &'static str,
    prefix_mode: PrefixMode,
    max_new_tokens: usize,
    sampling: SamplingConfig,
    compute_policy: &'static str,
    trained_depth: DepthEvidence,
    examples: Vec<Example>,
    baseline: Scores,
    depths: Vec<DepthReport>,
}

#[derive(Serialize)]
struct DepthReport {
    loop_count: Option<u32>,
    logical_depth: u32,
    trained_depth_support: DepthSupport,
    quality: Scores,
    compute: Compute,
    results: Vec<CaseReport>,
}

#[derive(Default, Serialize)]
struct Compute {
    forward_calls: u64,
    prompt_tokens: TokenCount,
    sampled_tokens: TokenCount,
    forwarded_positions: TokenCount,
    generation_wall_ns: u64,
    estimated_forward_flops: f64,
}

#[derive(Serialize)]
struct CaseReport {
    id: CaseId,
    completion_bytes: usize,
    completion_preview: String,
    verdict: Verdict,
    stop: StopReason,
    prompt_tokens: TokenCount,
    sampled_tokens: TokenCount,
    first_token_latency_ns: Option<u64>,
    generation_wall_ns: u64,
}

fn sweep<'a>(
    generator: &Generator<'a>,
    checkpoint_id: Uuid,
    recipe: &Recipe,
    evidence: DepthEvidence,
    mut authorize: impl FnMut() -> Result<()>,
    cancelled: impl Fn() -> bool,
) -> Result<SweepReport<'a>> {
    let split = Split::HeldOut;
    let examples: Vec<_> = synthetic::examples(split).collect();
    let prompts = encode_prompts(generator, &examples, recipe.max_new_tokens)?;
    let baseline = synthetic::baseline(&examples);
    let mut depths = Vec::with_capacity(recipe.loop_counts.len().max(1));
    let mut settings = GenerationConfig {
        max_new_tokens: recipe.max_new_tokens,
        report_candidates: 0,
        loop_count: None,
        prefix: PrefixMode::Full,
        sampling: recipe.sampling(),
    };
    let config = generator.model.config();
    let dense = recipe.loop_counts.is_empty().then_some(None);
    for loop_count in dense
        .into_iter()
        .chain(recipe.loop_counts.iter().copied().map(Some))
    {
        settings.loop_count = loop_count;
        let logical_depth = match config.recurrence().zip(loop_count) {
            Some((rec, loops)) => rec.prelude_layers + rec.core_layers * loops + rec.coda_layers,
            None => config.shape().n_layers,
        };
        let mut results = Vec::with_capacity(examples.len());
        let mut compute = Compute::default();
        let (matmul, attention) = training_flops(config, 1, 1, logical_depth);
        let matmul_per_position = matmul / 3.0;
        let attention_per_pair = attention / 3.0;
        for (case, prompt) in examples.iter().zip(&prompts) {
            let result = generate(
                generator,
                settings,
                case,
                prompt,
                &mut authorize,
                &cancelled,
            )?;
            compute.record(&result, matmul_per_position, attention_per_pair)?;
            results.push(result);
        }
        let quality = synthetic::summarize(
            results
                .iter()
                .map(|result| (result.id.task, result.verdict)),
        );
        depths.push(DepthReport {
            loop_count,
            logical_depth,
            trained_depth_support: evidence.support(loop_count),
            quality,
            compute,
            results,
        });
    }
    Ok(SweepReport {
        checkpoint_id,
        native_checkpoint_digest: generator.model_digest,
        tokenizer_digest: generator.tokenizer_digest,
        suite_version: synthetic::SUITE_VERSION,
        split,
        held_out_seed: split.seed(),
        development_seed: Split::Development.seed(),
        answer_policy: synthetic::ANSWER_POLICY,
        completion_policy: "Score the exact emitted text at EOS or the declared token cap; \
                            never extract a partial answer from prose.",
        baseline_policy: synthetic::BASELINE_POLICY,
        prefix_mode: settings.prefix,
        max_new_tokens: recipe.max_new_tokens,
        sampling: settings.sampling,
        compute_policy: "Full-prefix forward estimates include projections and square attention; \
                         wall latency includes permit waits and readbacks, excludes loading; \
                         energy is accounted for the whole worker attempt, not allocated to depths.",
        trained_depth: evidence,
        examples,
        baseline,
        depths,
    })
}

fn encode_prompts(
    generator: &Generator<'_>,
    examples: &[Example],
    max_new_tokens: usize,
) -> Result<Vec<Vec<u16>>> {
    let context = generator.model.config().shape().context_length;
    examples
        .iter()
        .map(|case| {
            let prompt = generator.continuation_prompt(&case.prompt);
            if prompt.len() + max_new_tokens > context {
                return Err(invalid(format!(
                    "synthetic context too short for {:?} case {}: {} prompt tokens plus \
                     {max_new_tokens} completion tokens exceed checkpoint context {context}",
                    case.id.task,
                    case.id.index,
                    prompt.len(),
                )));
            }
            Ok(prompt)
        })
        .collect()
}

fn generate(
    generator: &Generator<'_>,
    settings: GenerationConfig,
    case: &Example,
    prompt: &[u16],
    authorize: &mut impl FnMut() -> Result<()>,
    cancelled: &impl Fn() -> bool,
) -> Result<CaseReport> {
    let mut completion = String::new();
    let mut permit_error = None;
    let mut after_forward = false;
    let summary = generator.generate(
        prompt,
        settings,
        || {
            // Generator checks on both sides of each forward. Its synchronous
            // logit readback belongs to that same watchdog-protected unit.
            if std::mem::take(&mut after_forward) {
                return cancelled();
            }
            match authorize() {
                Ok(()) => {
                    after_forward = true;
                    false
                }
                Err(error) => {
                    permit_error = Some(error);
                    true
                }
            }
        },
        |event| {
            match event {
                GenerationEvent::Token { text, .. } | GenerationEvent::Flush(text) => {
                    completion.push_str(text);
                }
            }
            Ok(())
        },
    );
    if let Some(error) = permit_error {
        return Err(error);
    }
    let summary = summary?;
    if summary.stop == StopReason::Cancelled {
        return Err(WorkerError::Stopped.into());
    }
    let verdict = synthetic::score_completion(case.expected, &completion);
    let completion_bytes = completion.len();
    let completion_preview = if completion_bytes <= MAX_COMPLETION_PREVIEW_BYTES {
        completion
    } else {
        let mut end = MAX_COMPLETION_PREVIEW_BYTES;
        while !completion.is_char_boundary(end) {
            end -= 1;
        }
        completion[..end].to_owned()
    };
    Ok(CaseReport {
        id: case.id,
        completion_bytes,
        completion_preview,
        verdict,
        stop: summary.stop,
        prompt_tokens: TokenCount::new(u64::try_from(prompt.len())?),
        sampled_tokens: TokenCount::new(u64::try_from(summary.token_ids.len())?),
        first_token_latency_ns: summary
            .first_token_latency
            .map(|latency| u64::try_from(latency.as_nanos()))
            .transpose()?,
        generation_wall_ns: u64::try_from(summary.elapsed.as_nanos())?,
    })
}

impl Compute {
    // Full reference decode does one forward per sampled token (including
    // selected EOS). Prefix lengths L_i = prompt + i, for 0 <= i < sampled.
    // A forward estimates projections ~ L_i, square attention ~ L_i². The
    // coefficients use the workspace estimator's forward-only MAC fraction.
    fn record(
        &mut self,
        result: &CaseReport,
        matmul_per_position: f64,
        attention_per_pair: f64,
    ) -> Result<()> {
        self.prompt_tokens = self.prompt_tokens.checked_add(result.prompt_tokens)?;
        self.sampled_tokens = self.sampled_tokens.checked_add(result.sampled_tokens)?;
        self.forward_calls = self.sampled_tokens.get();
        self.generation_wall_ns = self
            .generation_wall_ns
            .checked_add(result.generation_wall_ns)
            .ok_or_else(|| invalid("synthetic generation wall time overflow"))?;
        for i in 0..result.sampled_tokens.get() {
            let prefix_length = result.prompt_tokens.checked_add(TokenCount::new(i))?;
            self.forwarded_positions = self.forwarded_positions.checked_add(prefix_length)?;
            let length = prefix_length.get() as f64;
            self.estimated_forward_flops +=
                matmul_per_position * length + attention_per_pair * length * length;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
