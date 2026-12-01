use std::io;

use lillm_core::config::TrainingLoops;
use lillm_inference::generation::{
    GenerationConfig, GenerationEvent, Generator, PrefixMode, StopReason,
};
use lillm_inference::sampling::{Candidate, Sampler, SamplingMode};
use lillm_registry::specs::JobSpec;
use lillm_telemetry::events::{EventKind, SamplePayload, StreamKind};
use lillm_telemetry::jsonl::EventClock;
use lillm_train::worker::{ChildContext, WorkerError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use super::source::Source;
use super::{JobResult, check_depth, check_running, db, device, invalid, log};

#[tracing::instrument(skip_all, fields(job_id = %child.job_id()), err)]
pub(crate) async fn generate(mut child: ChildContext) -> JobResult {
    let JobSpec::Generate {
        session_id,
        checkpoint_id,
        prompt,
        generation_json,
        loops,
        compare_with,
    } = &child.envelope().spec
    else {
        return Err(invalid("not a generation job").into());
    };
    let (session_id, checkpoint_id) = (*session_id, *checkpoint_id);
    let config = settings(generation_json, prompt, *loops, checkpoint_id, compare_with)?;
    let prompt = prompt.clone();
    let ids = std::iter::once(checkpoint_id)
        .chain(compare_with.iter().copied())
        .collect::<Vec<_>>();
    let clock = EventClock::new(jiff::Timestamp::now());
    let db = db(&child).await?;
    let device = device(&child, false)?;
    let mut output = log(&child, StreamKind::Samples)?;
    for (index, id) in ids.into_iter().enumerate() {
        if index != 0 {
            child.authorize_step()?;
        }
        let source = Source::resolve(&db, child.home(), id).await?;
        let model_config = &source.manifest.metadata.model;
        check_depth(model_config, config.loop_count)?;
        let model = source.load(&device)?;
        let model_digest = source.digest.to_string();
        let tokenizer_digest = source.manifest.metadata.data.tokenizer.to_string();
        let generator = Generator {
            model: &model,
            tokenizer: &source.tokenizer,
            device: &device,
            model_digest: &model_digest,
            tokenizer_digest: &tokenizer_digest,
        };
        let prompt_ids = generator.continuation_prompt(&prompt);
        if prompt_ids.len() > model_config.shape().context_length {
            return Err(invalid("encoded prompt exceeds checkpoint context").into());
        }
        check_running(&child)?;
        let mut sample = SamplePayload {
            optimizer_step: source.record.optimizer_step,
            prompt: prompt.clone(),
            prompt_token_ids: prompt_ids.iter().copied().map(u32::from).collect(),
            generated: String::new(),
            generated_token_ids: Vec::new(),
            seed: config.sampling.seed,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            loop_count: config.loop_count,
            stop_reason: "streaming".into(),
            logprob_mean: None,
        };
        if let SamplingMode::Stochastic {
            temperature,
            top_k,
            top_p,
        } = config.sampling.selection
        {
            sample.temperature = f64::from(temperature);
            sample.top_k = top_k.map(u32::try_from).transpose()?;
            sample.top_p = top_p;
        }
        let outside_training_depth = model_config
            .recurrence()
            .zip(config.loop_count)
            .is_some_and(|(r, n)| match r.training_loops() {
                TrainingLoops::Fixed { train_loops } => n != train_loops,
                TrainingLoops::Variable { variable_loops } => {
                    !(variable_loops.min..=variable_loops.max).contains(&n)
                }
            });
        let session = Comparison {
            session_id,
            checkpoint_id: id,
            checkpoint_digest: &model_digest,
            tokenizer_digest: &tokenizer_digest,
            architecture_digest: &source.manifest.architecture_digest,
            comparison_index: index,
        };
        append(
            &mut output,
            &clock,
            &session,
            &sample,
            &Frame::Start {
                config,
                outside_training_depth,
            },
        )?;
        let mut gate = ForwardGate::new(&mut child);
        let mut token_index = 0;
        let mut logprob_sum = 0.0;
        let result = generator.generate(
            &prompt_ids,
            config,
            || gate.cancelled(),
            |event| {
                let frame = match event {
                    GenerationEvent::Token {
                        selected,
                        log_probability,
                        candidates,
                        text,
                    } => {
                        token_index += 1;
                        logprob_sum += log_probability;
                        Frame::Token {
                            index: token_index,
                            selected,
                            log_probability,
                            candidates,
                            text,
                        }
                    }
                    GenerationEvent::Flush(text) => Frame::Flush { text },
                };
                // Incremental frames contain only a delta, never a copy of the
                // cumulative prompt/completion or a partially decoded code point.
                append(&mut output, &clock, &session, &sample, &frame).map_err(io::Error::other)
            },
        );
        let summary = result?;
        sample.prompt.clear();
        sample.prompt_token_ids.clear();
        sample.generated_token_ids = summary.token_ids.iter().copied().map(u32::from).collect();
        sample.logprob_mean = (token_index != 0).then(|| logprob_sum / token_index as f64);
        sample.stop_reason = match summary.stop {
            StopReason::EndToken => "end_token",
            StopReason::ContextLimit => "context_limit",
            StopReason::TokenLimit => "token_limit",
            StopReason::Cancelled => "cancelled",
        }
        .into();
        append(
            &mut output,
            &clock,
            &session,
            &sample,
            &Frame::Stop {
                first_token_latency_us: summary.first_token_latency.map(micros),
                elapsed_us: micros(summary.elapsed),
                tokens_per_second: summary.tokens_per_second,
                cache_bytes: summary.cache_bytes,
            },
        )?;
        if let Some(error) = gate.error {
            return Err(error.into());
        }
        check_running(&child)?;
    }
    Ok(())
}

fn settings(
    value: &Value,
    prompt: &str,
    loops: Option<u32>,
    checkpoint: Uuid,
    compare: &[Uuid],
) -> JobResult<GenerationConfig> {
    let config = GenerationConfig::deserialize(value)?;
    if !(1..=16_384).contains(&prompt.len())
        || !(1..=512).contains(&config.max_new_tokens)
        || config.report_candidates > 32
        || config.loop_count != loops
        || loops.is_some_and(|depth| !(1..=64).contains(&depth))
        || config.sampling.repetition_window > 16_384
        || matches!(config.sampling.selection, SamplingMode::Stochastic { top_k: Some(k), .. } if k > usize::from(u16::MAX))
        || matches!(config.prefix, PrefixMode::Cached { max_cache_bytes } if !(1..=512 * 1024 * 1024).contains(&max_cache_bytes))
        || compare.len() > 3
        || compare
            .iter()
            .enumerate()
            .any(|(i, id)| *id == checkpoint || compare[..i].contains(id))
    {
        return Err(invalid("generation limits, depth or comparison selection are invalid").into());
    }
    Sampler::new(config.sampling)?;
    Ok(config)
}

// Generator calls the cancellation predicate immediately before and after each
// synchronous logits read. Only the before-call may request a new permit.
struct ForwardGate<'a> {
    child: &'a mut ChildContext,
    before_forward: bool,
    error: Option<WorkerError>,
}

impl<'a> ForwardGate<'a> {
    fn new(child: &'a mut ChildContext) -> Self {
        Self {
            child,
            before_forward: true,
            error: None,
        }
    }

    fn cancelled(&mut self) -> bool {
        let result = if self.before_forward {
            self.child.authorize_step()
        } else {
            check_running(self.child)
        };
        self.before_forward = !self.before_forward;
        if let Err(error) = result {
            self.error = Some(error);
            return true;
        }
        false
    }
}

#[derive(Serialize)]
struct Comparison<'a> {
    session_id: Uuid,
    checkpoint_id: Uuid,
    checkpoint_digest: &'a str,
    tokenizer_digest: &'a str,
    architecture_digest: &'a str,
    comparison_index: usize,
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Frame<'a> {
    Start {
        config: GenerationConfig,
        outside_training_depth: bool,
    },
    Token {
        index: usize,
        selected: Candidate,
        log_probability: f64,
        candidates: &'a [Candidate],
        text: &'a str,
    },
    Flush {
        text: &'a str,
    },
    Stop {
        first_token_latency_us: Option<u64>,
        elapsed_us: u64,
        tokens_per_second: Option<f64>,
        cache_bytes: usize,
    },
}

fn append(
    log: &mut lillm_telemetry::jsonl::JsonlLog,
    clock: &EventClock,
    comparison: &Comparison<'_>,
    sample: &SamplePayload,
    frame: &Frame<'_>,
) -> JobResult {
    #[derive(Serialize)]
    struct Payload<'a> {
        #[serde(flatten)]
        sample: &'a SamplePayload,
        #[serde(flatten)]
        comparison: &'a Comparison<'a>,
        #[serde(flatten)]
        frame: &'a Frame<'a>,
    }
    log.append(
        EventKind::Sample,
        &Payload {
            sample,
            comparison,
            frame,
        },
        clock,
    )?;
    Ok(())
}

fn micros(duration: std::time::Duration) -> u64 {
    duration.as_micros().try_into().unwrap_or(u64::MAX)
}
