//! Sampling in score order, independent of the model and tensor backend.

use std::collections::HashSet;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// How a token is chosen from the model scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SamplingMode {
    /// Choose the best adjusted score; equal scores favour the lower token ID.
    #[default]
    Greedy,
    /// Sample from the filtered categorical distribution.
    Stochastic {
        /// Positive finite divisor applied to the adjusted logits.
        temperature: f32,
        /// At most this many candidates before nucleus filtering.
        top_k: Option<usize>,
        /// Keep the smallest sorted prefix whose mass reaches this threshold.
        top_p: Option<f64>,
    },
}

/// Sampler settings for one reproducible stream.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingConfig {
    /// Greedy or stochastic selection.
    pub selection: SamplingMode,
    /// Independent ChaCha20 seed; greedy selection does not consume randomness.
    pub seed: u64,
    /// Multiply negative logits and divide positive logits for repeated tokens.
    pub repetition_penalty: f32,
    /// Only this many of the most recent prompt and generated tokens count.
    pub repetition_window: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            selection: SamplingMode::Greedy,
            seed: 0,
            repetition_penalty: 1.0,
            repetition_window: 0,
        }
    }
}

/// A candidate in the final selection distribution.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Index in the tokenizer vocabulary.
    pub token_id: u16,
    /// Unadjusted model logit.
    pub logit: f32,
    /// Normalised probability after filtering (one for greedy selection).
    pub probability: f64,
}

/// Invalid sampler configuration or scores.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum SamplingError {
    /// Stochastic options or repetition settings are out of range.
    #[error(
        "temperature must be finite and positive, top_k positive, top_p in (0, 1], and repetition penalty finite and at least 1"
    )]
    Settings,
    /// The vocabulary does not fit the byte-level tokenizer's ID representation.
    #[error("sampling vocabulary must contain 1..=65535 scores")]
    Vocabulary,
    /// Negative infinity is a mask; NaN and positive infinity are model errors.
    #[error("logit for token {0} is NaN or positive infinity")]
    Nonfinite(u16),
    /// Every candidate was masked.
    #[error("no eligible token after masking")]
    NoCandidates,
}

/// Stateful sampler. A seed is applied once, not once per token.
pub struct Sampler {
    config: SamplingConfig,
    rng: ChaCha20Rng,
}

impl Sampler {
    /// Validate parameters without consuming random numbers.
    pub fn new(config: SamplingConfig) -> Result<Self, SamplingError> {
        if !config.repetition_penalty.is_finite()
            || config.repetition_penalty < 1.0
            || matches!(config.selection, SamplingMode::Stochastic { temperature, top_k, top_p }
                if !temperature.is_finite() || temperature <= 0.0 || top_k == Some(0)
                    || top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)))
        {
            return Err(SamplingError::Settings);
        }
        Ok(Self {
            config,
            rng: ChaCha20Rng::seed_from_u64(config.seed),
        })
    }

    /// Compute the exact selection distribution. Apply sign-aware repetition,
    /// temperature, top-k, max-subtracted softmax, then top-p and renormalisation.
    /// Compute exponentials and sums in f64; at least the maximum has weight 1.
    pub fn candidates(
        &self,
        logits: &[f32],
        history: &[u16],
        allowed: impl Fn(u16) -> bool,
    ) -> Result<Vec<Candidate>, SamplingError> {
        if logits.is_empty() || logits.len() > u16::MAX as usize {
            return Err(SamplingError::Vocabulary);
        }
        let penalty = f64::from(self.config.repetition_penalty);
        let repeated: HashSet<u16> = if penalty == 1.0 {
            HashSet::new()
        } else {
            history[history.len().saturating_sub(self.config.repetition_window)..]
                .iter()
                .copied()
                .collect()
        };
        let mut scores = Vec::new();
        let greedy = self.config.selection == SamplingMode::Greedy;
        for (index, &logit) in logits.iter().enumerate() {
            let token_id = index as u16;
            if logit.is_nan() || logit == f32::INFINITY {
                return Err(SamplingError::Nonfinite(token_id));
            }
            if logit == f32::NEG_INFINITY || !allowed(token_id) {
                continue;
            }
            let mut score = f64::from(logit);
            if repeated.contains(&token_id) {
                score = if score < 0.0 {
                    score * penalty
                } else {
                    score / penalty
                };
            }
            let candidate = Candidate {
                token_id,
                logit,
                probability: score,
            };
            if !greedy || scores.is_empty() {
                scores.push(candidate);
            } else if score > scores[0].probability {
                scores[0] = candidate;
            }
        }
        if scores.is_empty() {
            return Err(SamplingError::NoCandidates);
        }
        let SamplingMode::Stochastic {
            temperature,
            top_k,
            top_p,
        } = self.config.selection
        else {
            scores[0].probability = 1.0;
            return Ok(scores);
        };
        let descending = |a: &Candidate, b: &Candidate| {
            b.probability
                .partial_cmp(&a.probability)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.token_id.cmp(&b.token_id))
        };
        if let Some(k) = top_k.filter(|&k| k < scores.len()) {
            scores.select_nth_unstable_by(k, descending);
            scores.truncate(k);
        }
        scores.sort_unstable_by(descending);
        let max = scores[0].probability;
        let mut mass = 0.0;
        for candidate in &mut scores {
            candidate.probability = ((candidate.probability - max) / f64::from(temperature)).exp();
            mass += candidate.probability;
        }
        scores.retain(|candidate| candidate.probability > 0.0);
        if let Some(p) = top_p.filter(|&p| p < 1.0) {
            let threshold = p * mass;
            let mut kept = 0.0;
            let mut count = 0;
            for candidate in &scores {
                kept += candidate.probability;
                count += 1;
                if kept >= threshold {
                    break;
                }
            }
            scores.truncate(count);
            mass = kept;
        }
        for candidate in &mut scores {
            candidate.probability /= mass;
        }
        Ok(scores)
    }

    /// Return the selected token and filtered distribution for inspection.
    pub fn sample(
        &mut self,
        logits: &[f32],
        history: &[u16],
        allowed: impl Fn(u16) -> bool,
    ) -> Result<(Candidate, Vec<Candidate>), SamplingError> {
        let candidates = self.candidates(logits, history, allowed)?;
        let selected = if candidates.len() == 1 {
            candidates[0]
        } else {
            let draw = self.rng.random::<f64>();
            let mut cumulative = 0.0;
            let mut chosen = candidates[candidates.len() - 1];
            for &candidate in &candidates {
                cumulative += candidate.probability;
                if draw < cumulative {
                    chosen = candidate;
                    break;
                }
            }
            chosen
        };
        Ok((selected, candidates))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_precedes_nucleus_and_first_crossing_is_retained() -> Result<(), SamplingError> {
        let sampler = Sampler::new(SamplingConfig {
            selection: SamplingMode::Stochastic {
                temperature: 2.0,
                top_k: Some(3),
                top_p: Some(0.7),
            },
            ..Default::default()
        })?;
        // Adjusted weights are 8:4:2:1, so top-k mass is 14 and top-p keeps 8 and 4.
        let logits = [8.0_f32.ln(), 4.0_f32.ln(), 2.0_f32.ln(), 0.0].map(|x| x * 2.0);
        let candidates = sampler.candidates(&logits, &[], |_| true)?;
        assert_eq!(
            candidates.iter().map(|c| c.token_id).collect::<Vec<_>>(),
            [0, 1],
            "nucleus membership"
        );
        assert!(
            (candidates[0].probability - 2.0 / 3.0).abs() < 1e-7,
            "renormalised reference probability"
        );
        Ok(())
    }

    #[test]
    fn seed_is_reproducible_across_multiple_draws() -> Result<(), SamplingError> {
        let config = SamplingConfig {
            seed: 42,
            selection: SamplingMode::Stochastic {
                temperature: 1.0,
                top_k: None,
                top_p: None,
            },
            ..Default::default()
        };
        let mut first = Sampler::new(config)?;
        let mut second = Sampler::new(config)?;
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let logits = [0.0, 0.0, 0.0];
            let a = first.sample(&logits, &[], |_| true)?.0.token_id;
            let b = second.sample(&logits, &[], |_| true)?.0.token_id;
            assert_eq!(a, b, "same seed must replay every draw");
            seen.insert(a);
        }
        assert!(seen.len() > 1, "don't reseed for each draw");
        Ok(())
    }

    #[test]
    fn sign_aware_penalty_uses_only_recent_tokens() -> Result<(), SamplingError> {
        let sampler = Sampler::new(SamplingConfig {
            repetition_penalty: 2.0,
            repetition_window: 1,
            ..Default::default()
        })?;
        assert_eq!(
            sampler.candidates(&[-2.0, -3.0], &[1, 0], |_| true)?[0].token_id,
            1,
            "repeated negative score becomes more negative"
        );
        assert_eq!(
            sampler.candidates(&[4.0, 3.0], &[1, 0], |_| true)?[0].token_id,
            1,
            "repeated positive score is divided"
        );
        assert_eq!(
            sampler.candidates(&[3.0, 3.0], &[], |_| true)?[0].token_id,
            0,
            "ties follow token ID"
        );
        Ok(())
    }

    #[test]
    fn invalid_scores_and_empty_candidates_are_distinct() -> Result<(), SamplingError> {
        let sampler = Sampler::new(SamplingConfig::default())?;
        assert_eq!(
            sampler.candidates(&[1.0], &[], |_| false),
            Err(SamplingError::NoCandidates),
            "mask removes every candidate"
        );
        assert_eq!(
            sampler.candidates(&[f32::NEG_INFINITY], &[], |_| true),
            Err(SamplingError::NoCandidates),
            "negative infinity masks a score"
        );
        assert_eq!(
            sampler.candidates(&[f32::NAN], &[], |_| true),
            Err(SamplingError::Nonfinite(0)),
            "NaN is not a mask"
        );
        assert!(
            matches!(
                Sampler::new(SamplingConfig {
                    selection: SamplingMode::Stochastic {
                        temperature: 0.0,
                        top_k: None,
                        top_p: None
                    },
                    ..Default::default()
                }),
                Err(SamplingError::Settings)
            ),
            "zero temperature is not stochastic"
        );
        Ok(())
    }
}
