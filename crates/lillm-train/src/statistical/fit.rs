//! Fit sparse counts on exactly the supplied eligible training stream.
//!
//! The fit consumes the same [`BatchSource`] stream, batch plan and cursor as
//! the neural comparator, so its exposure is matched by construction and the
//! source's own exposure accounting cross-checks the counted events. Work is
//! bounded by the configured limits and authorised per micro-batch through the
//! permit closure; a fit that counts nothing is refused.

use std::num::NonZeroU64;
use std::time::Instant;

use lillm_data::dataset::Split;
use lillm_data::units::TokenCount;

use super::stream::{self, attested_exposure};
use super::table::Builder;
use super::{FitFacts, FitStop, NgramConfig, NgramCounts, StatisticalError};
use crate::pretrain::{BatchSource, CallbackError, Control};

impl NgramCounts {
    /// Count one `(history, target)` event per loss-masked target of the
    /// stream, from `start` until the source ends or a limit or the permit
    /// stops the fit. Whole micro-batches are consumed or skipped, never
    /// sliced. Only a source that attests a training-split exposure bound to
    /// its identity is accepted, and the counted events must equal the
    /// source's committed valid-target delta over the consumed prefix.
    #[tracing::instrument(level = "info", skip_all, fields(order = ?config.order), err)]
    pub fn fit<S: BatchSource>(
        source: &mut S,
        start: &S::Cursor,
        config: &NgramConfig,
        mut authorize: impl FnMut() -> Result<Control, CallbackError>,
    ) -> Result<Self, StatisticalError> {
        config.validate()?;
        let identity = source.identity();
        let first = attested_exposure(source, start)?;
        if first.split != Split::Train {
            return Err(StatisticalError::Provenance(
                "statistical counts may only be fitted on the training split",
            ));
        }
        let vocab = config.vocab_size.get();
        if let Some((_, tokenizer)) = source.scored_text()
            && tokenizer.vocab_size() != vocab as usize
        {
            return Err(StatisticalError::Provenance(
                "configured vocabulary differs from the source tokenizer",
            ));
        }
        source
            .validate_cursor(start)
            .map_err(StatisticalError::Source)?;
        let started = Instant::now();
        let mut builder = Builder::new(config.limits.max_entries.map(NonZeroU64::get));
        let mut cursor = start.clone();
        let mut valid = TokenCount::ZERO;
        let mut batches = 0u64;
        let stop = loop {
            if reached(config.limits.max_elapsed_ms, started)? {
                break FitStop::TimeLimit;
            }
            if let Control::Stop(reason) = authorize()? {
                break FitStop::Stopped(reason);
            }
            if config
                .limits
                .max_batches
                .is_some_and(|max| batches >= max.get())
            {
                break FitStop::BatchLimit;
            }
            let Some((batch, next)) = source.next(&cursor).map_err(StatisticalError::Source)?
            else {
                break FitStop::Exhausted;
            };
            if next == cursor {
                return Err(StatisticalError::Batch(
                    "batch source returned the same cursor",
                ));
            }
            let totals = stream::validate(&batch, vocab, config.limits.max_rows)?;
            if let Some(cap) = config.limits.max_valid_tokens
                && valid.checked_add(totals.valid)? > cap
            {
                break FitStop::TokenLimit;
            }
            for event in stream::events(&batch, config.order) {
                builder.add(config.order, event.history, event.target)?;
            }
            valid = valid.checked_add(totals.valid)?;
            batches += 1;
            cursor = next;
        };
        let last = attested_exposure(source, &cursor)?;
        if last.split != Split::Train
            || last.valid_targets.checked_sub(first.valid_targets)? != valid
        {
            return Err(StatisticalError::Provenance(
                "counted targets disagree with the source's committed training exposure",
            ));
        }
        if valid == TokenCount::ZERO {
            return Err(StatisticalError::Invalid(
                "statistical fit consumed no training targets",
            ));
        }
        let table = builder.finish()?;
        let elapsed_ms = u64::try_from(started.elapsed().as_millis())
            .map_err(|_| StatisticalError::Overflow("elapsed time"))?;
        let contexts = u64::try_from(table.contexts())
            .map_err(|_| StatisticalError::Overflow("context count"))?;
        let entries = u64::try_from(table.entries())
            .map_err(|_| StatisticalError::Overflow("entry count"))?;
        Ok(Self {
            order: config.order,
            alpha: config.alpha,
            vocab_size: vocab,
            table,
            facts: FitFacts {
                model_id: config.model_id,
                software_version: env!("CARGO_PKG_VERSION").into(),
                order: config.order,
                alpha: config.alpha,
                vocab_size: vocab,
                data: identity,
                split: Split::Train,
                exposure: Some(last),
                cursor: serde_json::to_value(&cursor)?,
                valid_targets: valid,
                batches,
                elapsed_ms,
                contexts,
                entries,
                stop,
            },
        })
    }
}

fn reached(limit: Option<NonZeroU64>, started: Instant) -> Result<bool, StatisticalError> {
    let elapsed = u64::try_from(started.elapsed().as_millis())
        .map_err(|_| StatisticalError::Overflow("elapsed time"))?;
    Ok(limit.is_some_and(|limit| elapsed >= limit.get()))
}
