//! CPU-only statistical n-gram language-model baselines (spec §8.2.4, A41).
//!
//! # Model
//!
//! For order `n ∈ {1, 2, 3}`, a history `h` of `n − 1` tokens and a target `w`:
//!
//! ```text
//! p(w | h) = (c(h, w) + α) / (c(h) + α·V)
//! ```
//!
//! `c(h, w)` is the sparse integer count of `(h, w)` events in the fitted
//! stream, `c(h) = Σ_w c(h, w)` is the stored context total, `α` is a finite
//! positive smoothing constant and `V` is the full prediction support: every
//! vocabulary id, exactly the softmax support of the neural comparator,
//! control tokens included. The distribution is normalised over the whole
//! support (`Σ_w p(w | h) = 1`). An unseen context (`c(h) = 0`) yields exactly
//! the uniform distribution `1/V`; there is no lower-order backoff.
//!
//! # Stream policy (shared with the neural comparator)
//!
//! Counts come only from the supplied [`crate::pretrain::BatchSource`], the same stream the
//! neural comparator consumes. For every loss-masked target at position `p` of
//! a row, the history is the input at slot `p` and up to `n − 2` earlier
//! input slots of the **same segment** (a document or a document window). A
//! segment start resets the history, so no event crosses a document or window
//! boundary and no future token is read. At a segment start the missing
//! history slots are filled with an out-of-vocabulary start marker (never a
//! token), while a document's BOS is itself an ordinary history token. EOS is
//! an ordinary target; padding slots never produce events.
//!
//! # Evaluation
//!
//! Held-out scoring uses the identical target and raw-byte policy as
//! [`crate::evaluation`] (loss-masked targets including EOS; natural bytes
//! only; the same coverage digest recipe), so [`compare`] accepts the neural
//! [`EvaluationReport`] produced from the same source and cursor.
//!
//! This is a reference baseline, not the neural hashed n-gram memory of
//! spec §4.2.5, not a teacher and not a substitute for random-initialisation
//! neural training.

mod evaluate;
mod fit;
mod generate;
mod store;
mod stream;
mod table;

#[cfg(test)]
mod tests;

use std::io;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::PathBuf;

use lillm_data::batching::Exposure;
use lillm_data::dataset::Split;
use lillm_data::units::{CountError, TokenCount};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::{DataIdentity, Sha256Digest};
use crate::evaluation::EvaluationReport;
use crate::pretrain::{CallbackError, SourceError, StopReason};

pub use evaluate::{EvaluationRole, Scored, ScoredOutcome, UniformReference, evaluate};
pub use generate::{GenerationMode, GenerationOptions, GenerationStop, Sample, generate};
pub use store::{CountsManifest, PendingCounts, PublishedCounts};

use table::Table;

/// N-gram order: the number of tokens in one counted event, history plus target.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// `p(w)`.
    Unigram,
    /// `p(w | h)`.
    Bigram,
    /// `p(w | h₁, h₂)`.
    Trigram,
}

impl Order {
    /// Every supported order, ascending.
    pub const ALL: [Self; 3] = [Self::Unigram, Self::Bigram, Self::Trigram];

    /// Number of tokens per event, `n`.
    pub const fn n(self) -> u8 {
        match self {
            Self::Unigram => 1,
            Self::Bigram => 2,
            Self::Trigram => 3,
        }
    }

    /// Number of conditioning tokens, `n − 1`.
    pub const fn history_len(self) -> usize {
        (self.n() - 1) as usize
    }
}

/// Resource caps local to one fit. System energy is enforced by the supervisor
/// through the permit closure; whole micro-batches are never sliced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitLimits {
    /// Maximum counted targets; a batch that would exceed it is not consumed.
    pub max_valid_tokens: Option<TokenCount>,
    /// Maximum micro-batches consumed from the stream.
    pub max_batches: Option<NonZeroU64>,
    /// Cumulative active wall time in milliseconds.
    pub max_elapsed_ms: Option<NonZeroU64>,
    /// Maximum distinct `(history, target)` entries in the sparse table.
    /// Exceeding it fails the fit instead of truncating the stream silently.
    pub max_entries: Option<NonZeroU64>,
    /// Maximum rows accepted in one micro-batch.
    pub max_rows: NonZeroU64,
}

/// Validated smoothing and resource configuration of one fit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramConfig {
    /// Stable model ID reserved by the fit submission.
    pub model_id: Uuid,
    /// Event length, history plus target.
    pub order: Order,
    /// Additive smoothing constant `α`; finite and strictly positive.
    pub alpha: f64,
    /// Full prediction support `V`: every id of the comparator's vocabulary.
    pub vocab_size: NonZeroU32,
    /// Local resource caps.
    pub limits: FitLimits,
}

impl NgramConfig {
    /// Fail before consuming any data. `α·V` must also be finite and positive
    /// because it is the normaliser of an unseen context.
    pub fn validate(&self) -> Result<(), StatisticalError> {
        let vocab = self.vocab_size.get();
        let mass = self.alpha * f64::from(vocab);
        if !self.alpha.is_finite() || self.alpha <= 0.0 || !mass.is_finite() || mass <= 0.0 {
            return Err(StatisticalError::Config(
                "smoothing alpha must be finite and positive with a finite positive alpha·V",
            ));
        }
        if vocab > u32::from(u16::MAX) {
            return Err(StatisticalError::Config(
                "vocabulary must leave room for 16-bit token ids",
            ));
        }
        if self.limits.max_valid_tokens == Some(TokenCount::ZERO) {
            return Err(StatisticalError::Config("token bound must be positive"));
        }
        Ok(())
    }
}

/// Why a fit stopped counting at the most recent consumed micro-batch.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitStop {
    /// The source returned end-of-stream.
    Exhausted,
    /// The next whole micro-batch would exceed the configured token bound.
    TokenLimit,
    /// The configured micro-batch bound was consumed.
    BatchLimit,
    /// Cumulative active wall time reached the configured bound.
    TimeLimit,
    /// The permit withheld further work.
    Stopped(StopReason),
}

/// Exact fit facts persisted beside the counts.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FitFacts {
    /// Unique immutable identity of this fitted model.
    pub model_id: Uuid,
    /// LiLLM software version that performed the fit.
    pub software_version: String,
    /// Event length.
    pub order: Order,
    /// Additive smoothing constant.
    pub alpha: f64,
    /// Full prediction support.
    pub vocab_size: u32,
    /// Training split and tokenizer identity of the fitted stream.
    pub data: DataIdentity,
    /// Split of the fitted stream; only training data may be fitted.
    pub split: Split,
    /// Exact source exposure at the final cursor, when the source attests it.
    pub exposure: Option<Exposure>,
    /// Serialised source cursor of the next unconsumed micro-batch.
    pub cursor: serde_json::Value,
    /// Counted `(history, target)` events; equals `Σ_h c(h)`.
    pub valid_targets: TokenCount,
    /// Micro-batches consumed.
    pub batches: u64,
    /// Active wall time of the fit in milliseconds.
    pub elapsed_ms: u64,
    /// Distinct histories in the sparse table.
    pub contexts: u64,
    /// Distinct `(history, target)` entries in the sparse table.
    pub entries: u64,
    /// Why counting stopped.
    pub stop: FitStop,
}

/// Fitted sparse counts of one order with their persisted provenance.
///
/// Construct with [`NgramCounts::fit`] or [`NgramCounts::load`]. All lookups
/// are read-only and allocate nothing beyond their result.
#[derive(Clone, Debug)]
pub struct NgramCounts {
    order: Order,
    alpha: f64,
    vocab_size: u32,
    table: Table,
    facts: FitFacts,
}

impl NgramCounts {
    /// Exact fit facts.
    #[must_use]
    pub fn facts(&self) -> &FitFacts {
        &self.facts
    }

    /// Event length.
    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// Additive smoothing constant `α`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Full prediction support `V`.
    #[must_use]
    pub const fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Upper bound on the heap bytes held by the compact count table.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.table.resident_bytes()
    }

    /// Refuse counts fitted with another order, smoothing or support.
    pub fn check_config(&self, config: &NgramConfig) -> Result<(), StatisticalError> {
        config.validate()?;
        if config.order != self.order
            || config.alpha != self.alpha
            || config.vocab_size.get() != self.vocab_size
        {
            return Err(StatisticalError::Provenance(
                "counts were fitted with a different order, smoothing or vocabulary",
            ));
        }
        Ok(())
    }

    /// Stored context total `c(h)`, zero for an unseen history. `history` holds
    /// at most `n − 1` ids, oldest first; missing slots count as a segment start.
    pub fn context_total(&self, history: &[u16]) -> Result<u64, StatisticalError> {
        Ok(self.table.total(self.resolve_history(history)?))
    }

    /// Stored event count `c(h, w)`, zero when absent. See [`Self::context_total`].
    pub fn count(&self, history: &[u16], target: u16) -> Result<u64, StatisticalError> {
        self.lookup(history, target).map(|(count, _)| count)
    }

    /// `(c(h, w) + α) / (c(h) + α·V)`. See [`Self::context_total`].
    pub fn probability(&self, history: &[u16], target: u16) -> Result<f64, StatisticalError> {
        let (count, total) = self.lookup(history, target)?;
        Ok(self.density(count, total))
    }

    /// Natural logarithm of [`Self::probability`].
    pub fn log_probability(&self, history: &[u16], target: u16) -> Result<f64, StatisticalError> {
        self.probability(history, target).map(f64::ln)
    }

    /// Normalised densities of every id in the support, in id order.
    pub fn probabilities(&self, history: &[u16]) -> Result<Vec<f64>, StatisticalError> {
        let packed = self.resolve_history(history)?;
        let context = self.table.context(packed);
        let total = context.map_or(0, |row| row.total);
        let mut densities = vec![self.density(0, total); self.vocab_size as usize];
        if let Some(context) = context {
            for (id, count) in self.table.context_entries(context) {
                densities[usize::from(id)] = self.density(count, total);
            }
        }
        Ok(densities)
    }

    /// Additive-smoothing density for one event against its context total.
    fn density(&self, count: u64, total: u64) -> f64 {
        (count as f64 + self.alpha) / (total as f64 + self.alpha * f64::from(self.vocab_size))
    }

    /// Pack a caller-supplied history, left-padded with the start marker.
    fn resolve_history(&self, history: &[u16]) -> Result<u64, StatisticalError> {
        if history.len() > self.order.history_len() {
            return Err(StatisticalError::Invalid(
                "history is longer than the fitted order allows",
            ));
        }
        if history.iter().any(|&id| u32::from(id) >= self.vocab_size) {
            return Err(StatisticalError::Invalid(
                "history token outside the fitted vocabulary",
            ));
        }
        let mut slots = [table::HISTORY_START; 2];
        for (slot, &id) in slots.iter_mut().rev().zip(history.iter().rev()) {
            *slot = id;
        }
        Ok(table::pack_history(self.order, slots))
    }

    /// Stored event count and context total of one validated event.
    fn lookup(&self, history: &[u16], target: u16) -> Result<(u64, u64), StatisticalError> {
        let packed = self.resolve_history(history)?;
        if u32::from(target) >= self.vocab_size {
            return Err(StatisticalError::Invalid(
                "target outside the fitted vocabulary",
            ));
        }
        Ok(self.table.context(packed).map_or((0, 0), |context| {
            (self.table.count(context, target), context.total)
        }))
    }
}

/// Why two held-out evaluations cannot be compared.
///
/// The rule is the one the trainer applies to its own repeated validations:
/// identical valid and processed targets, batch count, exhaustion, raw bytes
/// and (when proven) coverage digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mismatch {
    /// Different number of scored targets.
    ValidTokens,
    /// Different number of processed positions.
    ProcessedTokens,
    /// Different number of micro-batches.
    Batches,
    /// One source was exhausted and the other was not.
    Exhausted,
    /// Different raw natural byte counts.
    RawBytes,
    /// Different ordered natural target bytes.
    RawCoverage,
}

/// Two evaluations over identical held-out coverage.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Comparison {
    /// Neural comparator report.
    pub neural: EvaluationReport,
    /// Statistical report over the same targets.
    pub statistical: EvaluationReport,
    /// `neural.cross_entropy − statistical.cross_entropy`; negative favours the neural model.
    pub neural_minus_statistical_ce: f64,
    /// `neural.bits_per_byte − statistical.bits_per_byte` when both are available.
    pub neural_minus_statistical_bpb: Option<f64>,
}

/// Check that two reports scored the same held-out stream under the same policy.
pub fn same_coverage(a: &EvaluationReport, b: &EvaluationReport) -> Result<(), Mismatch> {
    if a.valid_tokens != b.valid_tokens {
        return Err(Mismatch::ValidTokens);
    }
    if a.processed_tokens != b.processed_tokens {
        return Err(Mismatch::ProcessedTokens);
    }
    if a.batches != b.batches {
        return Err(Mismatch::Batches);
    }
    if a.exhausted != b.exhausted {
        return Err(Mismatch::Exhausted);
    }
    if a.raw_bytes != b.raw_bytes {
        return Err(Mismatch::RawBytes);
    }
    if a.raw_coverage.is_some() && a.raw_coverage != b.raw_coverage {
        return Err(Mismatch::RawCoverage);
    }
    Ok(())
}

/// Compare a neural report with a statistical report over identical coverage.
pub fn compare(
    neural: &EvaluationReport,
    statistical: &EvaluationReport,
) -> Result<Comparison, Mismatch> {
    same_coverage(neural, statistical)?;
    Ok(Comparison {
        neural: *neural,
        statistical: *statistical,
        neural_minus_statistical_ce: neural.cross_entropy - statistical.cross_entropy,
        neural_minus_statistical_bpb: neural
            .bits_per_byte
            .zip(statistical.bits_per_byte)
            .map(|(n, s)| n - s),
    })
}

/// Failure of a statistical fit, evaluation, generation or artefact operation.
#[derive(Debug, thiserror::Error)]
pub enum StatisticalError {
    /// A configuration field or field combination is invalid.
    #[error("invalid statistical configuration: {0}")]
    Config(&'static str),
    /// The batch source rejected a cursor or failed to read.
    #[error("batch source: {0}")]
    Source(#[source] SourceError),
    /// The permit callback failed. The operation fails closed.
    #[error("statistical callback: {0}")]
    Callback(#[from] CallbackError),
    /// Batch contents violate the packed-batch contract.
    #[error("invalid batch: {0}")]
    Batch(&'static str),
    /// Source, split, tokenizer, vocabulary or reloaded facts disagree.
    #[error("statistical provenance mismatch: {0}")]
    Provenance(&'static str),
    /// A configured resource bound was exceeded.
    #[error("statistical resource limit exceeded: {0}")]
    Limit(&'static str),
    /// Checked token arithmetic failed.
    #[error(transparent)]
    Count(#[from] CountError),
    /// A count or index exceeded its integer representation.
    #[error("statistical {0} overflow")]
    Overflow(&'static str),
    /// Filesystem failure on a statistical artefact.
    #[error("statistical artefact I/O at {path}: {source}")]
    Io {
        /// Affected path.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// Manifest serialisation or syntax failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A persisted artefact is corrupt, inconsistent or incompatible.
    #[error("invalid statistical artefact: {0}")]
    Invalid(&'static str),
}
