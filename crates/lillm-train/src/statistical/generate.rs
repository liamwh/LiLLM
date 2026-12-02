//! Deterministic bounded generation from a fitted model.
//!
//! The policy mirrors native inference (`lillm-inference`): only natural
//! tokens and the EOS/SEP end tokens may be selected, the smoothed density is
//! renormalised over that allowed set, generation stops at an end token or the
//! configured token bound, and bytes are decoded with replacement. Randomness
//! comes from an explicitly seeded ChaCha20 stream, so a `(counts, prompt,
//! options)` triple always yields the same sample; a caller permit is consulted
//! before every token so long bounded requests stay under worker accounting.
//! The reported log probabilities describe the renormalised selection
//! distribution, not the full-support evaluation density.

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use lillm_data::tokenizer::{BpeTokenizer, InvalidBytePolicy, SpecialToken, Utf8StreamDecoder};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

use super::table::{Context, HISTORY_START, SLOTS, pack_history};
use super::{NgramCounts, StatisticalError};
use crate::pretrain::{CallbackError, Control, StopReason};

/// Control ids native inference never selects; EOS and SEP end the sequence.
const DISALLOWED: [SpecialToken; 5] = [
    SpecialToken::Pad,
    SpecialToken::Bos,
    SpecialToken::User,
    SpecialToken::Assistant,
    SpecialToken::System,
];

/// How each step picks a token from the renormalised distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationMode {
    /// Highest probability; equal densities favour the lowest id.
    #[default]
    Greedy,
    /// Draw from the renormalised distribution with the seeded ChaCha20 stream.
    Sample,
}

/// Bounds and selection of one generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationOptions {
    /// Greedy or seeded stochastic selection.
    pub mode: GenerationMode,
    /// ChaCha20 seed; greedy selection consumes no randomness.
    pub seed: u64,
    /// Maximum completion tokens, including an end token.
    pub max_new_tokens: NonZeroUsize,
}

/// Why generation finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationStop {
    /// EOS or SEP was selected and is the last reported id.
    EndToken,
    /// The completion token bound was reached.
    TokenLimit,
    /// The permit withheld the next token; the sample holds the tokens so far.
    Stopped(StopReason),
}

/// One completed sample with its measured facts.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Sample {
    /// Completion ids in order, including an end token when selected.
    pub token_ids: Vec<u16>,
    /// Decoded natural text with invalid bytes replaced.
    pub text: String,
    /// Why generation finished.
    pub stop: GenerationStop,
    /// Sum of `ln` renormalised selection probabilities.
    pub sum_log_probability: f64,
    /// Wall time of the whole generation.
    pub elapsed: Duration,
    /// Completion tokens per elapsed second, when defined.
    pub tokens_per_second: Option<f64>,
}

/// Generate a bounded completion for `prompt`. The model conditions on the
/// last `n − 1` prompt ids; a shorter prompt counts as a segment start. The
/// prompt must be nonempty and lie inside the fitted vocabulary. The permit
/// is consulted before every token; a stop returns the partial sample with
/// [`GenerationStop::Stopped`] and a permit error fails the call.
#[tracing::instrument(level = "debug", skip_all, err)]
pub fn generate(
    counts: &NgramCounts,
    tokenizer: &BpeTokenizer,
    prompt: &[u16],
    options: GenerationOptions,
    mut authorize: impl FnMut() -> Result<Control, CallbackError>,
) -> Result<Sample, StatisticalError> {
    let vocab = counts.vocab_size();
    if tokenizer.vocab_size() != vocab as usize {
        return Err(StatisticalError::Provenance(
            "generation tokenizer differs from the fitted vocabulary",
        ));
    }
    if prompt.is_empty() {
        return Err(StatisticalError::Config(
            "generation prompt must contain at least one token",
        ));
    }
    if prompt.iter().any(|&id| u32::from(id) >= vocab) {
        return Err(StatisticalError::Config(
            "prompt token outside the fitted vocabulary",
        ));
    }
    let started = Instant::now();
    let mut rng = ChaCha20Rng::seed_from_u64(options.seed);
    let mut utf8 = Utf8StreamDecoder::new(InvalidBytePolicy::Replace);
    let mut history = [HISTORY_START; SLOTS];
    for (slot, &id) in history
        .iter_mut()
        .rev()
        .zip(prompt.iter().rev())
        .take(counts.order().history_len())
    {
        *slot = id;
    }
    let mut token_ids = Vec::with_capacity(options.max_new_tokens.get().min(4096));
    let mut text = String::new();
    let mut sum_log_probability = 0.0;
    let stop = loop {
        if token_ids.len() == options.max_new_tokens.get() {
            break GenerationStop::TokenLimit;
        }
        if let Control::Stop(reason) = authorize()? {
            break GenerationStop::Stopped(reason);
        }
        let context = counts.table.context(pack_history(counts.order(), history));
        let mixture = Mixture::new(counts, context);
        let (token, log_probability) = match options.mode {
            GenerationMode::Greedy => mixture.greedy(),
            GenerationMode::Sample => mixture.sample(&mut rng),
        };
        token_ids.push(token);
        sum_log_probability += log_probability;
        if matches!(
            SpecialToken::from_id(token),
            Some(SpecialToken::Eos | SpecialToken::Sep)
        ) {
            break GenerationStop::EndToken;
        }
        let bytes = tokenizer
            .token_bytes(token)
            .ok_or(StatisticalError::Invalid("sampled token has no bytes"))?;
        let decoded = utf8
            .push(bytes)
            .map_err(|_| StatisticalError::Invalid("sampled text is not UTF-8"))?;
        text.push_str(&decoded);
        history = [history[1], token];
    };
    if !matches!(stop, GenerationStop::Stopped(_)) {
        let tail = utf8
            .finish()
            .map_err(|_| StatisticalError::Invalid("sampled text is not UTF-8"))?;
        text.push_str(&tail);
    }
    let elapsed = started.elapsed();
    Ok(Sample {
        tokens_per_second: (!elapsed.is_zero())
            .then(|| token_ids.len() as f64 / elapsed.as_secs_f64()),
        token_ids,
        text,
        stop,
        sum_log_probability,
        elapsed,
    })
}

/// Whether native inference may select `id`.
fn allowed(id: u16) -> bool {
    matches!(
        SpecialToken::from_id(id),
        None | Some(SpecialToken::Eos | SpecialToken::Sep)
    )
}

/// Disallowed control ids strictly below `bound`.
fn disallowed_below(bound: u16) -> u32 {
    DISALLOWED.iter().filter(|token| token.id() < bound).count() as u32
}

/// The renormalised selection distribution of one step: the allowed seen
/// entries of the context, each with its unnormalised mass, plus the uniform
/// mass of every allowed unseen id.
struct Mixture {
    vocab: u32,
    /// `(target, mass)` of the allowed seen entries, ascending by target.
    seen: Vec<(u16, f64)>,
    /// Mass of one allowed unseen id.
    per_unseen: f64,
    /// Allowed ids without an entry in the context.
    unseen_allowed: u32,
    /// Total mass over the allowed set; every probability divides by it.
    normaliser: f64,
}

impl Mixture {
    /// Masses are `(c(h, w) + α) / (c(h) + α·V)` with `c(h) = 0` for an
    /// unseen context, so an unseen context is uniform over the allowed set.
    fn new(counts: &NgramCounts, context: Option<&Context>) -> Self {
        let vocab = counts.vocab_size();
        let alpha = counts.alpha();
        let denominator =
            context.map_or(0, |context| context.total) as f64 + alpha * f64::from(vocab);
        let per_unseen = alpha / denominator;
        let seen: Vec<_> = context
            .into_iter()
            .flat_map(|context| counts.table.context_entries(context))
            .filter(|(target, _)| allowed(*target))
            .map(|(target, count)| (target, (count as f64 + alpha) / denominator))
            .collect();
        let allowed_total = vocab - disallowed_below(vocab as u16);
        let unseen_allowed = allowed_total - seen.len() as u32;
        let normaliser = per_unseen * f64::from(unseen_allowed)
            + seen.iter().map(|&(_, mass)| mass).sum::<f64>();
        Self {
            vocab,
            seen,
            per_unseen,
            unseen_allowed,
            normaliser,
        }
    }

    /// Highest-count seen entry; a context without allowed entries predicts
    /// the lowest allowed id.
    fn greedy(&self) -> (u16, f64) {
        let mut best: Option<(u16, f64)> = None;
        for &(target, mass) in &self.seen {
            if best.is_none_or(|(_, best_mass)| mass > best_mass) {
                best = Some((target, mass));
            }
        }
        match best {
            Some((target, mass)) => (target, (mass / self.normaliser).ln()),
            None => (self.nth_unseen(0), (self.per_unseen / self.normaliser).ln()),
        }
    }

    /// Inverse-CDF draw: walk the seen entries, then locate the drawn rank
    /// among the equally massive unseen ids by binary search.
    fn sample(&self, rng: &mut ChaCha20Rng) -> (u16, f64) {
        let draw = rng.random::<f64>() * self.normaliser;
        let mut cumulative = 0.0;
        for &(target, mass) in &self.seen {
            cumulative += mass;
            if draw < cumulative {
                return (target, (mass / self.normaliser).ln());
            }
        }
        if self.unseen_allowed == 0 {
            // Rounding placed the draw past the last seen entry.
            let (target, mass) = self.seen[self.seen.len() - 1];
            return (target, (mass / self.normaliser).ln());
        }
        let residual = (draw - cumulative).max(0.0);
        let rank = (residual / self.per_unseen)
            .floor()
            .min(f64::from(self.unseen_allowed - 1)) as u32;
        (
            self.nth_unseen(rank),
            (self.per_unseen / self.normaliser).ln(),
        )
    }

    /// Allowed ids strictly below `bound` that have no entry in the context.
    fn unseen_below(&self, bound: u32) -> u32 {
        let allowed = bound - disallowed_below(bound as u16);
        let seen = self
            .seen
            .partition_point(|&(target, _)| u32::from(target) < bound) as u32;
        allowed - seen
    }

    /// The `rank`-th (zero-based) allowed unseen id.
    fn nth_unseen(&self, rank: u32) -> u16 {
        let mut low = 0u32;
        let mut high = self.vocab - 1;
        while low < high {
            let middle = low + (high - low) / 2;
            if self.unseen_below(middle + 1) > rank {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        low as u16
    }
}
