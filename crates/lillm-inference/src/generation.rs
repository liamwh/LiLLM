//! Native single-sequence continuation and streaming decode.

use std::io;
use std::time::{Duration, Instant};

use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::{DType, TensorData};
use lillm_core::model::{CacheKey, ForwardInput, KvCache, Model, ModelError};
use lillm_data::tokenizer::{BpeTokenizer, InvalidBytePolicy, SpecialToken, Utf8StreamDecoder};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::sampling::{Candidate, Sampler, SamplingConfig, SamplingError};

/// How the session computes prefix logits. Cache failures never change this mode.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum PrefixMode {
    /// Use the entire prefix on each step (reference path, no KV allocation).
    Full,
    /// Prefill once and append one token at a time.
    Cached {
        /// Maximum projected resident K/V and n-gram history storage.
        max_cache_bytes: usize,
    },
}

/// Bounds and sampler for a single generation session.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationConfig {
    /// Finite upper bound for completion tokens. Must be positive.
    pub max_new_tokens: usize,
    /// Number of post-filter candidates to report for each step, possibly zero.
    pub report_candidates: usize,
    /// Fixed depth for this session; required for a recurrent model.
    pub loop_count: Option<u32>,
    /// Prefix computation policy.
    pub prefix: PrefixMode,
    /// Selection and random seed.
    pub sampling: SamplingConfig,
}

/// Why the session finished. EOS and end-of-turn are emitted as IDs only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Model selected EOS or the turn separator.
    EndToken,
    /// The prompt plus completion filled the model context.
    ContextLimit,
    /// The requested number of completion tokens was reached.
    TokenLimit,
    /// Cancellation was observed between model invocations.
    Cancelled,
}

/// Values reported synchronously in generation order.
#[derive(Clone, Copy, Debug)]
pub enum GenerationEvent<'a> {
    /// A sampled token, which can complete zero or more UTF-8 characters.
    Token {
        /// Selected ID, raw logit and final sampling probability.
        selected: Candidate,
        /// Natural logarithm of the selected sampling probability.
        log_probability: f64,
        /// Up to the requested number of candidates after filtering.
        candidates: &'a [Candidate],
        /// Decoded characters that became complete at this token.
        text: &'a str,
    },
    /// Replacement text for an incomplete code point at a normal stop.
    Flush(&'a str),
}

/// Generation facts measured by this process, not including model loading.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerationSummary {
    /// Reason for termination, including cancellation.
    pub stop: StopReason,
    /// Completion IDs including an end token, if selected.
    pub token_ids: Vec<u16>,
    /// Actual session seed.
    pub seed: u64,
    /// Time until the first token was selected, including prefill.
    pub first_token_latency: Option<Duration>,
    /// Wall time including synchronous event delivery.
    pub elapsed: Duration,
    /// Completion tokens per elapsed second, when defined.
    pub tokens_per_second: Option<f64>,
    /// Maximum resident K/V and n-gram history bytes observed, not peak allocator usage.
    pub cache_bytes: usize,
}

/// Failure to preflight, run or publish a completion.
#[derive(Debug, Error)]
pub enum GenerationError {
    /// Prompt is empty or longer than the model context.
    #[error("prompt must contain between 1 and {0} tokens")]
    Prompt(usize),
    /// Model and tokenizer must describe the same vocabulary.
    #[error("model vocabulary {model} differs from tokenizer vocabulary {tokenizer}")]
    Vocabulary {
        /// Model logit width.
        model: usize,
        /// Number of tokenizer entries.
        tokenizer: usize,
    },
    /// Invalid generation limit or device.
    #[error("generation requires positive max_new_tokens and a non-autodiff device")]
    Settings,
    /// Selected inference depth is inconsistent with the architecture.
    #[error(
        "loop_count must be set within 1..=max_inference_loops for Loop and absent for dense models"
    )]
    Depth,
    /// The requested cache exceeds the admitted bound; no uncached retry occurs.
    #[error("projected KV storage exceeds the {0}-byte limit")]
    CacheLimit(usize),
    /// Model shape, state or device failure.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Failed to read an FP32 logits row.
    #[error("could not read FP32 logits")]
    Logits,
    /// Invalid scores or sampling settings.
    #[error(transparent)]
    Sampling(#[from] SamplingError),
    /// Invalid token decode.
    #[error(transparent)]
    Decode(#[from] lillm_data::tokenizer::DecodeError),
    /// Stream consumer failed to persist an event.
    #[error("could not deliver generation event: {0}")]
    Sink(#[from] io::Error),
}

/// A loaded model and tokenizer with fixed identities. Each call creates a new
/// cache, so changing the depth or supplying a different prompt always prefills.
pub struct Generator<'a> {
    /// Inference model on the given device (not an autodiff model).
    pub model: &'a Model,
    /// Tokenizer paired with the checkpoint or bundle.
    pub tokenizer: &'a BpeTokenizer,
    /// Device of the loaded model.
    pub device: &'a Device,
    /// Verified checkpoint or bundle digest.
    pub model_digest: &'a str,
    /// Verified tokenizer digest.
    pub tokenizer_digest: &'a str,
}

impl Generator<'_> {
    /// Encode base-model continuation with BOS and literal user text. Chat
    /// clients must explicitly render a tokenizer chat template instead.
    pub fn continuation_prompt(&self, prompt: &str) -> Vec<u16> {
        let mut tokens = vec![SpecialToken::Bos.id()];
        tokens.extend(self.tokenizer.encode(prompt));
        tokens
    }

    /// Decode from explicit prompt tokens with no truncation. Call `cancelled`
    /// before every forward pass and after it returns, before emitting more text.
    /// The worker must enforce time and energy limits outside this synchronous
    /// method, including while a backend call is in progress.
    pub fn generate(
        &self,
        prompt: &[u16],
        config: GenerationConfig,
        mut cancelled: impl FnMut() -> bool,
        emit: impl FnMut(GenerationEvent<'_>) -> io::Result<()>,
    ) -> Result<GenerationSummary, GenerationError> {
        let start = Instant::now();
        let shape = self.model.config().shape();
        if shape.vocab_size != self.tokenizer.vocab_size() {
            return Err(GenerationError::Vocabulary {
                model: shape.vocab_size,
                tokenizer: self.tokenizer.vocab_size(),
            });
        }
        if config.max_new_tokens == 0 || self.device.is_autodiff() {
            return Err(GenerationError::Settings);
        }
        if prompt.is_empty() || prompt.len() > shape.context_length {
            return Err(GenerationError::Prompt(shape.context_length));
        }
        let mut sampler = Sampler::new(config.sampling)?;
        let depth = match (self.model.config().recurrence(), config.loop_count) {
            (None, None) => shape.n_layers,
            (Some(lp), Some(r)) if (1..=lp.max_inference_loops).contains(&r) => {
                lp.prelude_layers + r * lp.core_layers + lp.coda_layers
            }
            _ => return Err(GenerationError::Depth),
        };
        let mut cache = match config.prefix {
            PrefixMode::Full => None,
            PrefixMode::Cached { max_cache_bytes } => {
                // Before producing the last token we have forwarded at most
                // L+N-1 positions. Geometric growth can occupy almost twice that.
                let requested = prompt
                    .len()
                    .saturating_add(config.max_new_tokens)
                    .min(shape.context_length);
                if requested == prompt.len() {
                    None
                } else {
                    let mut max_positions = prompt.len();
                    while max_positions < requested - 1 {
                        max_positions = max_positions.saturating_mul(2).min(shape.context_length);
                    }
                    let bytes = [
                        depth as usize,
                        shape.n_kv_heads,
                        shape.d_head,
                        max_positions,
                        2,
                        DType::F32.size(),
                    ]
                    .into_iter()
                    .try_fold(1, usize::checked_mul)
                    .zip(KvCache::ngram_history_bytes(self.model.config(), 1))
                    .and_then(|(kv, history)| kv.checked_add(history));
                    if bytes.is_none_or(|bytes| bytes > max_cache_bytes) {
                        return Err(GenerationError::CacheLimit(max_cache_bytes));
                    }
                    Some(KvCache::new_keyed(
                        self.model.config(),
                        1,
                        CacheKey {
                            model_digest: self.model_digest.into(),
                            tokenizer_digest: self.tokenizer_digest.into(),
                            loop_count: config.loop_count,
                        },
                        DType::F32,
                        self.device,
                    )?)
                }
            }
        };
        let mut cache_bytes = 0;
        let mut summary = decode(
            prompt,
            shape.context_length,
            config,
            start,
            &mut sampler,
            self.tokenizer,
            |prefix| {
                if cancelled() {
                    return Ok(None);
                }
                let logits = next_logits(
                    self.model,
                    self.device,
                    prefix,
                    config.loop_count,
                    cache.as_mut(),
                )?;
                cache_bytes = cache.as_ref().map_or(0, KvCache::bytes);
                if cancelled() {
                    if let Some(cache) = &mut cache {
                        cache.reset();
                    }
                    return Ok(None);
                }
                Ok(Some(logits))
            },
            emit,
        )?;
        summary.cache_bytes = cache_bytes;
        Ok(summary)
    }
}

/// Compute only the requested last logit row for sampling: the full-prefix
/// path recomputes all tokens, while the cache path only appends unseen ones.
fn next_logits(
    model: &Model,
    device: &Device,
    prefix: &[u16],
    loop_count: Option<u32>,
    cache: Option<&mut KvCache>,
) -> Result<Vec<f32>, GenerationError> {
    let total = prefix.len();
    let start = cache.as_ref().map_or(0, |cache| cache.cache_len());
    let n = total - start;
    let token_ids: Tensor<2, Int> = Tensor::from_data(
        TensorData::new(
            prefix[start..].iter().copied().map(i32::from).collect(),
            [1, n],
        ),
        device,
    );
    let position_ids: Tensor<2, Int> = Tensor::from_data(
        TensorData::new((start..total).map(|p| p as i32).collect(), [1, n]),
        device,
    );
    let logits = if let Some(cache) = cache {
        let pad_mask: Tensor<2, Bool> =
            Tensor::from_data(TensorData::new(vec![true; total], [1, total]), device);
        model.forward_step(token_ids, position_ids, pad_mask, cache, loop_count)?
    } else {
        let attention_mask = Tensor::from_data(
            TensorData::new(vec![true; total * total], [1, 1, total, total]),
            device,
        );
        model
            .forward(ForwardInput {
                token_ids,
                position_ids,
                attention_mask,
                loop_count,
            })?
            .logits
    };
    let vocab = model.config().shape().vocab_size;
    logits
        .slice([0..1, n - 1..n, 0..vocab])
        .cast(DType::F32)
        .into_data()
        .try_to_vec()
        .map_err(|_| GenerationError::Logits)
}

// Model execution and stream delivery are separate so stop, UTF-8 and filtering
// have one implementation regardless of cached or full-prefix logits.
#[allow(clippy::too_many_arguments)]
fn decode(
    prompt: &[u16],
    context: usize,
    config: GenerationConfig,
    start: Instant,
    sampler: &mut Sampler,
    tokenizer: &BpeTokenizer,
    mut forward: impl FnMut(&[u16]) -> Result<Option<Vec<f32>>, GenerationError>,
    mut emit: impl FnMut(GenerationEvent<'_>) -> io::Result<()>,
) -> Result<GenerationSummary, GenerationError> {
    let mut prefix = prompt.to_vec();
    let mut utf8 = Utf8StreamDecoder::new(InvalidBytePolicy::Replace);
    let mut first_token_latency = None;
    let stop = loop {
        if prefix.len() == context {
            break StopReason::ContextLimit;
        }
        if prefix.len() - prompt.len() == config.max_new_tokens {
            break StopReason::TokenLimit;
        }
        let Some(logits) = forward(&prefix)? else {
            break StopReason::Cancelled;
        };
        let (selected, candidates) = sampler.sample(&logits, &prefix, |id| {
            matches!(
                SpecialToken::from_id(id),
                None | Some(SpecialToken::Eos | SpecialToken::Sep)
            )
        })?;
        first_token_latency.get_or_insert_with(|| start.elapsed());
        prefix.push(selected.token_id);
        let end = selected.token_id == SpecialToken::Eos.id()
            || selected.token_id == SpecialToken::Sep.id();
        let text = if end {
            String::new()
        } else {
            utf8.push(
                tokenizer
                    .token_bytes(selected.token_id)
                    .ok_or(GenerationError::Logits)?,
            )?
        };
        emit(GenerationEvent::Token {
            selected,
            log_probability: selected.probability.ln(),
            candidates: &candidates[..config.report_candidates.min(candidates.len())],
            text: &text,
        })?;
        if end {
            break StopReason::EndToken;
        }
    };
    if stop != StopReason::Cancelled {
        let tail = utf8.finish()?;
        if !tail.is_empty() {
            emit(GenerationEvent::Flush(&tail))?;
        }
    }
    let token_ids = prefix.split_off(prompt.len());
    let elapsed = start.elapsed();
    Ok(GenerationSummary {
        stop,
        seed: config.sampling.seed,
        first_token_latency,
        elapsed,
        tokens_per_second: (!elapsed.is_zero())
            .then(|| token_ids.len() as f64 / elapsed.as_secs_f64()),
        token_ids,
        cache_bytes: 0,
    })
}

#[cfg(test)]
mod tests;
