#![allow(clippy::panic, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::io::Cursor;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

use approx::assert_relative_eq;
use burn::prelude::Device;
use lillm_core::config::ModelConfig;
use lillm_core::model::{InitConfig, Model};
use lillm_data::batching::{BatchConfig, Exposure};
use lillm_data::dataset::{Split, import_fixture};
use lillm_data::shards::{BuildOptions, ShardSet, build_shards};
use lillm_data::tokenizer::{BpeTokenizer, MIN_VOCAB_SIZE, PretokenizerProfile, SpecialToken};
use proptest::prelude::*;
use uuid::Uuid;

use super::store::COUNTS_FORMAT;
use super::table::{Builder, HISTORY_START, Table};
use super::*;
use crate::config::{DataIdentity, Sha256Digest};
use crate::evaluation::{EvaluationOptions, EvaluationOutcome, EvaluationReport};
use crate::pretrain::{
    Batch, BatchSource, CallbackError, Control, ShardSource, SourceError, StopReason,
};

const BOS: u16 = SpecialToken::Bos.id();
const EOS: u16 = SpecialToken::Eos.id();
const PAD: u16 = SpecialToken::Pad.id();
const A: u16 = 97;
const B: u16 = 98;
const C: u16 = 99;
const VOCAB: u32 = 300;
const LN_2: f64 = std::f64::consts::LN_2;

fn nz(n: u64) -> NonZeroU64 {
    NonZeroU64::new(n).unwrap()
}

fn nzu(n: u64) -> NonZeroUsize {
    NonZeroUsize::new(n as usize).unwrap()
}

fn limits() -> FitLimits {
    FitLimits {
        max_valid_tokens: None,
        max_batches: None,
        max_elapsed_ms: None,
        max_entries: None,
        max_rows: nz(8),
    }
}

fn config_with(order: Order, vocab: u32) -> NgramConfig {
    NgramConfig {
        model_id: Uuid::now_v7(),
        order,
        alpha: 1.0,
        vocab_size: NonZeroU32::new(vocab).unwrap(),
        limits: limits(),
    }
}

fn config(order: Order) -> NgramConfig {
    config_with(order, VOCAB)
}

fn allow() -> impl FnMut() -> Result<Control, CallbackError> {
    || Ok(Control::Continue)
}

fn options(max_batches: u64, max_rows: u64) -> EvaluationOptions {
    EvaluationOptions {
        max_batches: nz(max_batches),
        max_rows: nz(max_rows),
        loop_count: None,
    }
}

fn doc(tokens: &[u16]) -> Vec<u16> {
    let mut document = vec![BOS];
    document.extend(tokens);
    document.push(EOS);
    document
}

fn empty_batch(rows: usize, len: usize) -> Batch {
    let n = rows * len;
    Batch {
        rows,
        sequence_len: len,
        input_ids: vec![i32::from(PAD); n],
        position_ids: vec![0; n],
        target_ids: vec![i32::from(PAD); n],
        loss_mask: vec![false; n],
        segment_ids: vec![-1; n],
        byte_lengths: None,
    }
}

/// Pack documents exactly like the production batcher: adjacent in-document
/// pairs, a new segment per document window, padded final rows.
fn pack(documents: &[Vec<u16>], rows: usize, len: usize, bytes: bool) -> Vec<Batch> {
    let mut batches = Vec::new();
    let mut next = 0;
    let mut offset = 0;
    while next < documents.len() {
        let mut batch = empty_batch(rows, len);
        for row in 0..rows {
            let mut filled = 0;
            let mut segment = 0;
            while next < documents.len() && filled < len {
                let document = &documents[next];
                let length = (document.len() - 1 - offset).min(len - filled);
                for (p, pair) in document[offset..=offset + length].windows(2).enumerate() {
                    let slot = row * len + filled + p;
                    batch.input_ids[slot] = i32::from(pair[0]);
                    batch.target_ids[slot] = i32::from(pair[1]);
                    batch.position_ids[slot] = p as i32;
                    batch.segment_ids[slot] = segment;
                    batch.loss_mask[slot] = true;
                }
                filled += length;
                segment += 1;
                offset += length;
                if offset == document.len() - 1 {
                    offset = 0;
                    next += 1;
                }
            }
        }
        if bytes {
            batch.byte_lengths = Some(
                batch
                    .target_ids
                    .iter()
                    .zip(&batch.loss_mask)
                    .map(|(&id, &selected)| u32::from(selected && id < 256))
                    .collect(),
            );
        }
        batches.push(batch);
    }
    batches
}

fn exposure(split: Split, identity: &DataIdentity, valid: u64) -> Exposure {
    Exposure {
        split,
        shards_sha256: *identity.dataset.as_bytes(),
        valid_targets: TokenCount::new(valid),
        eligible_documents: 1,
        eligible_raw_targets: TokenCount::new(valid),
        eligible_raw_bytes: valid,
        raw_target_exposures: TokenCount::ZERO,
        raw_byte_exposures: None,
        distinct_documents: 0,
        unique_raw_targets: TokenCount::ZERO,
        unique_raw_bytes: None,
        repeated_raw_targets: TokenCount::ZERO,
        epoch: 0,
        epoch_raw_targets: TokenCount::ZERO,
        epoch_documents: 0,
        buckets: Vec::new(),
        curriculum: None,
    }
}

#[derive(Clone)]
struct Fixture {
    identity: DataIdentity,
    raw: Sha256Digest,
    batches: Vec<Batch>,
    exposures: Vec<Option<Exposure>>,
    tokenizer: Option<BpeTokenizer>,
}

impl Fixture {
    fn from_batches(name: &[u8], split: Split, batches: Vec<Batch>, attest: bool) -> Self {
        let identity = DataIdentity {
            dataset: Sha256Digest::of(name),
            tokenizer: Sha256Digest::of(b"fixture tokenizer"),
        };
        let mut valid = 0;
        let mut exposures = vec![Some(exposure(split, &identity, 0))];
        if attest {
            for batch in &batches {
                valid += batch.loss_mask.iter().filter(|&&selected| selected).count() as u64;
                exposures.push(Some(exposure(split, &identity, valid)));
            }
        } else {
            exposures = vec![None; batches.len() + 1];
        }
        Self {
            identity,
            raw: Sha256Digest::of(b"raw split"),
            batches,
            exposures,
            tokenizer: None,
        }
    }

    fn new(
        name: &[u8],
        split: Split,
        documents: &[Vec<u16>],
        rows: usize,
        len: usize,
        bytes: bool,
    ) -> Self {
        Self::from_batches(name, split, pack(documents, rows, len, bytes), true)
    }

    fn with_tokenizer(mut self, tokenizer: BpeTokenizer) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    fn with_identity(mut self, identity: DataIdentity) -> Self {
        self.identity = identity;
        self
    }
}

impl BatchSource for Fixture {
    type Cursor = usize;

    fn identity(&self) -> DataIdentity {
        self.identity
    }

    fn scored_text(&self) -> Option<(Sha256Digest, &BpeTokenizer)> {
        self.tokenizer
            .as_ref()
            .map(|tokenizer| (self.raw, tokenizer))
    }

    fn exposure<'a>(&'a self, cursor: &'a usize) -> Option<&'a Exposure> {
        self.exposures.get(*cursor).and_then(Option::as_ref)
    }

    fn validate_cursor(&self, cursor: &usize) -> Result<(), SourceError> {
        if *cursor > self.batches.len() {
            return Err(std::io::Error::other("cursor outside frozen fixture").into());
        }
        Ok(())
    }

    fn next(&mut self, cursor: &usize) -> Result<Option<(Batch, usize)>, SourceError> {
        self.validate_cursor(cursor)?;
        Ok(self
            .batches
            .get(*cursor)
            .map(|batch| (batch.clone(), cursor + 1)))
    }
}

fn byte_tokenizer(text: &str) -> BpeTokenizer {
    BpeTokenizer::train(&[text], MIN_VOCAB_SIZE, PretokenizerProfile::LillmDefault).unwrap()
}

#[test]
fn hand_calculated_probabilities_normalisation_and_log_loss() {
    // Bigram counts: BOS→a ×2, a→a ×1, a→b ×2, b→EOS ×2 over N = 7 targets,
    // support V = 263: the byte tokenizer's 256 symbols and 7 controls.
    let documents = [doc(&[A, B]), doc(&[A, A, B])];
    let tokenizer = byte_tokenizer("ab");
    let mut train = Fixture::new(b"train", Split::Train, &documents, 1, 7, true)
        .with_tokenizer(tokenizer.clone());
    let mut valid = Fixture::new(b"valid", Split::Validation, &[doc(&[A, B])], 1, 4, true)
        .with_tokenizer(tokenizer);
    let support = |order| config_with(order, MIN_VOCAB_SIZE as u32);

    let bigram = NgramCounts::fit(&mut train, &0, &support(Order::Bigram), allow()).unwrap();
    assert_eq!(
        bigram.facts().valid_targets,
        TokenCount::new(7),
        "every loss-masked target including EOS is one event"
    );
    assert_eq!(
        bigram.facts().stop,
        FitStop::Exhausted,
        "small fixture drains"
    );
    assert_eq!(bigram.facts().entries, 4, "BOS→a, a→a, a→b, b→EOS");
    assert_eq!(bigram.facts().contexts, 3, "BOS, a, b");
    assert_eq!(
        bigram.count(&[BOS], A).unwrap(),
        2,
        "both documents start BOS a"
    );
    assert_eq!(bigram.count(&[A], B).unwrap(), 2, "a precedes b twice");
    assert_eq!(bigram.context_total(&[A]).unwrap(), 3, "a precedes a, a, b");
    assert_eq!(bigram.count(&[A], C).unwrap(), 0, "unseen pair");
    assert_eq!(
        bigram.context_total(&[EOS]).unwrap(),
        0,
        "EOS never precedes a target"
    );
    assert_relative_eq!(
        bigram.probability(&[A], B).unwrap(),
        3.0 / 266.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        bigram.probability(&[A], C).unwrap(),
        1.0 / 266.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        bigram.probability(&[BOS], A).unwrap(),
        3.0 / 265.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        bigram.probability(&[BOS], B).unwrap(),
        1.0 / 265.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        bigram.probability(&[EOS], A).unwrap(),
        1.0 / 263.0,
        epsilon = 1e-12
    );
    let densities = bigram.probabilities(&[A]).unwrap();
    assert_eq!(densities.len(), MIN_VOCAB_SIZE, "full prediction support");
    assert!(
        approx::relative_eq!(densities.iter().sum::<f64>(), 1.0, epsilon = 1e-12),
        "smoothed distribution normalises over the full support"
    );
    assert!(
        approx::relative_eq!(
            bigram.probabilities(&[EOS]).unwrap().iter().sum::<f64>(),
            1.0,
            epsilon = 1e-12
        ),
        "unseen context is uniform and normalised"
    );
    assert_relative_eq!(
        bigram.log_probability(&[A], B).unwrap(),
        (3.0_f64 / 266.0).ln(),
        epsilon = 1e-12
    );
    assert!(
        bigram.probability(&[BOS, A], A).is_err(),
        "history longer than the order is refused"
    );
    assert!(
        bigram.probability(&[A], MIN_VOCAB_SIZE as u16).is_err(),
        "target outside V"
    );

    let unigram = NgramCounts::fit(&mut train, &0, &support(Order::Unigram), allow()).unwrap();
    assert_eq!(
        unigram.facts().contexts,
        1,
        "a unigram has the single empty context"
    );
    assert_eq!(unigram.count(&[], A).unwrap(), 3, "a appears three times");
    assert_eq!(unigram.context_total(&[]).unwrap(), 7, "N = 7");
    assert_relative_eq!(
        unigram.probability(&[], A).unwrap(),
        4.0 / 270.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        unigram.probability(&[], B).unwrap(),
        3.0 / 270.0,
        epsilon = 1e-12
    );

    let trigram = NgramCounts::fit(&mut train, &0, &support(Order::Trigram), allow()).unwrap();
    assert_eq!(
        trigram.count(&[A, A], B).unwrap(),
        1,
        "only the second document has a a b"
    );
    assert_eq!(
        trigram.count(&[BOS], A).unwrap(),
        2,
        "short history is a segment start"
    );
    assert_eq!(
        trigram.count(&[A, BOS], A).unwrap(),
        0,
        "no window reaches back before BOS"
    );
    assert_relative_eq!(
        trigram.probability(&[A, A], B).unwrap(),
        2.0 / 264.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        trigram.probability(&[A, B], EOS).unwrap(),
        3.0 / 265.0,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        trigram.probability(&[BOS], A).unwrap(),
        3.0 / 265.0,
        epsilon = 1e-12
    );

    let outcome = evaluate(&bigram, &mut valid, &0, options(4, 1), allow()).unwrap();
    let ScoredOutcome::Complete(scored) = outcome else {
        panic!("uninterrupted evaluation must complete")
    };
    let tokens = -(3.0_f64 / 265.0).ln() - (3.0_f64 / 266.0).ln() - (3.0_f64 / 265.0).ln();
    let text = -(3.0_f64 / 265.0).ln() - (3.0_f64 / 266.0).ln();
    let report = &scored.report;
    assert_relative_eq!(report.sum_nll, tokens, epsilon = 1e-12);
    assert_relative_eq!(report.cross_entropy, tokens / 3.0, epsilon = 1e-12);
    assert_relative_eq!(
        report.perplexity.unwrap(),
        (tokens / 3.0).exp(),
        epsilon = 1e-12
    );
    assert_eq!(
        report.valid_tokens,
        TokenCount::new(3),
        "targets include EOS"
    );
    assert_eq!(
        report.processed_tokens,
        TokenCount::new(4),
        "one row of four slots"
    );
    assert_eq!(
        report.correct_tokens,
        TokenCount::new(3),
        "every context's argmax is the held-out target"
    );
    assert_eq!(scored.natural_targets, Some(2), "EOS carries no bytes");
    assert_eq!(report.raw_bytes, Some(2), "two single-byte natural targets");
    assert_relative_eq!(report.text_sum_nll.unwrap(), text, epsilon = 1e-12);
    assert!(
        approx::relative_eq!(
            report.bits_per_byte.unwrap(),
            text / (LN_2 * 2.0),
            epsilon = 1e-12
        ),
        "BPB uses natural bytes only"
    );
    assert!(report.exhausted, "single held-out batch drains the fixture");
    assert!(
        report.raw_coverage.is_some(),
        "byte provenance yields a coverage digest"
    );
    assert_eq!(report.loop_count, None, "statistical models have no depth");
    assert_eq!(
        scored.role,
        EvaluationRole::HeldOut,
        "validation split with another identity"
    );
    assert_eq!(
        scored.uniform,
        UniformReference::new(MIN_VOCAB_SIZE as u32, Some(2), Some(2)),
        "uniform reference shares support and natural coverage"
    );
    assert_relative_eq!(
        scored.uniform.cross_entropy,
        (MIN_VOCAB_SIZE as f64).ln(),
        epsilon = 1e-12
    );
    assert_relative_eq!(
        scored.uniform.bits_per_byte.unwrap(),
        (MIN_VOCAB_SIZE as f64).ln() / LN_2,
        epsilon = 1e-12
    );
    assert_eq!(scored.uniform.perplexity, MIN_VOCAB_SIZE as f64);
    assert_relative_eq!(
        scored.uniform.expected_accuracy,
        1.0 / MIN_VOCAB_SIZE as f64,
        epsilon = 1e-15
    );
    assert!(
        report.cross_entropy < scored.uniform.cross_entropy,
        "fitted bigram beats the analytic uniform reference on held-out text"
    );

    // Evaluating the fitted split itself is labelled, not refused.
    let mut again = train.clone();
    let outcome = evaluate(&bigram, &mut again, &0, options(1, 1), allow()).unwrap();
    let ScoredOutcome::Complete(training) = outcome else {
        panic!("uninterrupted evaluation must complete")
    };
    assert_eq!(
        training.role,
        EvaluationRole::TrainingSplit,
        "fitted dataset is training data"
    );
}

#[test]
fn segment_reset_and_window_continuation_never_cross_history() {
    let documents = [doc(&[A]), doc(&[B])];
    let mut train = Fixture::new(b"train", Split::Train, &documents, 1, 4, false);
    let trigram = NgramCounts::fit(&mut train, &0, &config(Order::Trigram), allow()).unwrap();
    assert_eq!(
        trigram.count(&[BOS], A).unwrap(),
        1,
        "second segment starts at its own BOS"
    );
    assert_eq!(
        trigram.count(&[BOS], B).unwrap(),
        1,
        "second segment starts at its own BOS"
    );
    assert_eq!(
        trigram.context_total(&[EOS, BOS]).unwrap(),
        0,
        "EOS of one document never conditions the next"
    );
    assert_eq!(
        trigram.count(&[BOS, A], EOS).unwrap(),
        1,
        "in-segment history is kept"
    );

    // [BOS a b | c EOS pad]: the continuation window may not see `b`.
    let documents = [doc(&[A, B, C])];
    let mut train = Fixture::new(b"train", Split::Train, &documents, 1, 3, false);
    let trigram = NgramCounts::fit(&mut train, &0, &config(Order::Trigram), allow()).unwrap();
    assert_eq!(
        trigram.count(&[A, B], C).unwrap(),
        1,
        "full in-window history"
    );
    assert_eq!(
        trigram.count(&[C], EOS).unwrap(),
        1,
        "continuation target is counted"
    );
    assert_eq!(
        trigram.count(&[B, C], EOS).unwrap(),
        0,
        "continuation resets history at the window"
    );
    assert_eq!(
        trigram.facts().valid_targets,
        TokenCount::new(4),
        "padding produces no event"
    );
}

#[test]
fn fit_refuses_non_training_unattested_empty_or_lying_streams() {
    let documents = [doc(&[A, B])];
    let mut held_out = Fixture::new(b"valid", Split::Validation, &documents, 1, 4, false);
    let error = NgramCounts::fit(&mut held_out, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Provenance(
                "statistical counts may only be fitted on the training split"
            )
        ),
        "{error}"
    );

    let mut unattested =
        Fixture::from_batches(b"train", Split::Train, pack(&documents, 1, 4, false), false);
    let error = NgramCounts::fit(&mut unattested, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Provenance("source does not attest its split exposure")
        ),
        "{error}"
    );

    let mut empty = Fixture::new(b"train", Split::Train, &[], 1, 4, false);
    let error = NgramCounts::fit(&mut empty, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Invalid("statistical fit consumed no training targets")
        ),
        "{error}"
    );

    let mut lying = Fixture::new(b"train", Split::Train, &documents, 1, 4, false);
    let inflated = exposure(Split::Train, &lying.identity, 4);
    lying.exposures[1] = Some(inflated);
    let error = NgramCounts::fit(&mut lying, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Provenance(
                "counted targets disagree with the source's committed training exposure"
            )
        ),
        "{error}"
    );

    let mut unbound = Fixture::new(b"train", Split::Train, &documents, 1, 4, false);
    unbound.exposures[0] = Some(exposure(
        Split::Train,
        &DataIdentity {
            dataset: Sha256Digest::of(b"other"),
            tokenizer: unbound.identity.tokenizer,
        },
        0,
    ));
    let error = NgramCounts::fit(&mut unbound, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Provenance(
                "source exposure is not bound to its declared dataset identity"
            )
        ),
        "{error}"
    );

    let mut unselected = empty_batch(1, 4);
    unselected.input_ids[0] = i32::from(BOS);
    unselected.target_ids[0] = i32::from(A);
    unselected.segment_ids[0] = 0;
    let mut unselected = Fixture::from_batches(b"train", Split::Train, vec![unselected], true);
    let error = NgramCounts::fit(&mut unselected, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Batch("micro-batch selects no valid targets")
        ),
        "{error}"
    );

    let mut stray = empty_batch(1, 4);
    stray.loss_mask[2] = true;
    stray.target_ids[2] = i32::from(A);
    let mut stray = Fixture::from_batches(b"train", Split::Train, vec![stray], true);
    let error = NgramCounts::fit(&mut stray, &0, &config(Order::Bigram), allow()).unwrap_err();
    assert!(matches!(error, StatisticalError::Batch(_)), "{error}");

    let mut foreign = Fixture::new(b"train", Split::Train, &documents, 1, 4, false);
    let mut mismatched = config(Order::Bigram);
    mismatched.vocab_size = NonZeroU32::new(1).unwrap();
    assert!(
        matches!(
            NgramCounts::fit(&mut foreign, &0, &mismatched, allow()),
            Err(StatisticalError::Batch(_))
        ),
        "every id must lie inside the vocabulary"
    );

    let fitted = NgramCounts::fit(
        &mut Fixture::new(b"train", Split::Train, &documents, 1, 4, false),
        &0,
        &config(Order::Bigram),
        allow(),
    )
    .unwrap();
    let mut other_tokenizer = Fixture::new(b"valid", Split::Validation, &documents, 1, 4, false)
        .with_identity(DataIdentity {
            dataset: Sha256Digest::of(b"valid"),
            tokenizer: Sha256Digest::of(b"another tokenizer"),
        });
    let error = evaluate(&fitted, &mut other_tokenizer, &0, options(1, 1), allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Provenance("held-out split must use the fitted tokenizer")
        ),
        "{error}"
    );

    let mut deep = options(1, 1);
    deep.loop_count = Some(2);
    let error = evaluate(
        &fitted,
        &mut Fixture::new(b"valid", Split::Validation, &documents, 1, 4, false),
        &0,
        deep,
        allow(),
    )
    .unwrap_err();
    assert!(matches!(error, StatisticalError::Config(_)), "{error}");

    let error = evaluate(
        &fitted,
        &mut Fixture::new(b"valid", Split::Validation, &[], 1, 4, false),
        &0,
        options(1, 1),
        allow(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Batch("evaluation selected no targets")
        ),
        "{error}"
    );

    let unattested = evaluate(
        &fitted,
        &mut Fixture::from_batches(
            b"valid",
            Split::Validation,
            pack(&documents, 1, 4, false),
            false,
        ),
        &0,
        options(1, 1),
        allow(),
    )
    .unwrap();
    assert!(
        matches!(
            unattested,
            ScoredOutcome::Complete(Scored {
                role: EvaluationRole::Unattested,
                ..
            })
        ),
        "{unattested:?}"
    );
}

#[test]
fn limits_and_permit_bound_the_fit() {
    let documents: Vec<_> = (0..6).map(|i| doc(&[A + (i % 3) as u16, B])).collect();
    let fitted = |source: &mut Fixture, config: &NgramConfig| {
        NgramCounts::fit(source, &0, config, allow()).unwrap()
    };

    let mut batch_limited = Fixture::new(b"train", Split::Train, &documents, 2, 3, false);
    let mut cfg = config(Order::Bigram);
    cfg.limits.max_batches = Some(nz(1));
    let counts = fitted(&mut batch_limited, &cfg);
    assert_eq!(
        counts.facts().stop,
        FitStop::BatchLimit,
        "one batch is consumed"
    );
    assert_eq!(counts.facts().batches, 1);
    assert_eq!(
        counts.facts().valid_targets,
        TokenCount::new(6),
        "two three-target documents"
    );

    let mut token_limited = Fixture::new(b"train", Split::Train, &documents, 2, 3, false);
    cfg.limits.max_batches = None;
    cfg.limits.max_valid_tokens = Some(TokenCount::new(7));
    let counts = fitted(&mut token_limited, &cfg);
    assert_eq!(
        counts.facts().stop,
        FitStop::TokenLimit,
        "the second batch would exceed seven targets"
    );
    assert_eq!(
        counts.facts().valid_targets,
        TokenCount::new(6),
        "batches are never sliced"
    );

    let mut exact = Fixture::new(b"train", Split::Train, &documents, 2, 4, false);
    cfg.limits.max_valid_tokens = Some(TokenCount::new(18));
    let counts = fitted(&mut exact, &cfg);
    assert_eq!(
        counts.facts().stop,
        FitStop::Exhausted,
        "an exact cap still drains the stream"
    );
    assert_eq!(counts.facts().valid_targets, TokenCount::new(18));

    let mut slow = Fixture::new(b"train", Split::Train, &documents, 2, 4, false);
    cfg.limits.max_valid_tokens = None;
    cfg.limits.max_elapsed_ms = Some(nz(1));
    let slow_permit = || {
        std::thread::sleep(Duration::from_millis(5));
        Ok(Control::Continue)
    };
    let counts = NgramCounts::fit(&mut slow, &0, &cfg, slow_permit).unwrap();
    assert_eq!(
        counts.facts().stop,
        FitStop::TimeLimit,
        "wall bound is checked before each batch"
    );
    assert_eq!(counts.facts().batches, 1);
    assert!(
        counts.facts().elapsed_ms >= 5,
        "facts record the active fit time"
    );

    let mut stopped = Fixture::new(b"train", Split::Train, &documents, 2, 4, false);
    cfg.limits.max_elapsed_ms = None;
    let mut calls = 0;
    let stopping = || {
        calls += 1;
        Ok(if calls == 2 {
            Control::Stop(StopReason::Budget)
        } else {
            Control::Continue
        })
    };
    let counts = NgramCounts::fit(&mut stopped, &0, &cfg, stopping).unwrap();
    assert_eq!(
        counts.facts().stop,
        FitStop::Stopped(StopReason::Budget),
        "permit stop ends the fit"
    );
    assert_eq!(
        counts.facts().batches,
        1,
        "the batch before the stop is kept"
    );

    let mut failing = Fixture::new(b"train", Split::Train, &documents, 2, 4, false);
    let failing_permit = || Err::<Control, CallbackError>(std::io::Error::other("ledger").into());
    let error = NgramCounts::fit(&mut failing, &0, &cfg, failing_permit).unwrap_err();
    assert!(matches!(error, StatisticalError::Callback(_)), "{error}");

    let mut narrow = Fixture::new(b"train", Split::Train, &documents, 2, 4, false);
    cfg.limits.max_rows = nz(1);
    let error = NgramCounts::fit(&mut narrow, &0, &cfg, allow()).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Batch("invalid packed batch dimensions")
        ),
        "{error}"
    );

    let mut tiny_table = Fixture::new(b"train", Split::Train, &documents, 2, 4, false);
    cfg.limits.max_rows = nz(8);
    cfg.limits.max_entries = Some(nz(4));
    let error = NgramCounts::fit(&mut tiny_table, &0, &cfg, allow()).unwrap_err();
    assert!(
        matches!(error, StatisticalError::Limit("sparse table entries")),
        "{error}"
    );

    let mut evaluation_stopped = Fixture::new(b"valid", Split::Validation, &documents, 2, 4, false);
    let fitted_model = fitted(
        &mut Fixture::new(b"train", Split::Train, &documents, 2, 4, false),
        &config(Order::Bigram),
    );
    let outcome = evaluate(
        &fitted_model,
        &mut evaluation_stopped,
        &0,
        options(4, 2),
        || Ok(Control::Stop(StopReason::Cancelled)),
    )
    .unwrap();
    assert_eq!(
        outcome,
        ScoredOutcome::Stopped(StopReason::Cancelled),
        "stopped evaluation yields no partial metric"
    );
    let bounded = evaluate(
        &fitted_model,
        &mut evaluation_stopped,
        &0,
        options(1, 2),
        allow(),
    )
    .unwrap();
    let ScoredOutcome::Complete(bounded) = bounded else {
        panic!("must complete")
    };
    assert_eq!(bounded.report.batches, 1, "batch cap bounds scoring");
    assert!(!bounded.report.exhausted, "source still has batches");
}

#[test]
fn configuration_rejects_invalid_smoothing_and_vocabulary() {
    for alpha in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let cfg = NgramConfig {
            alpha,
            ..config(Order::Bigram)
        };
        assert!(
            matches!(cfg.validate(), Err(StatisticalError::Config(_))),
            "alpha {alpha}"
        );
    }
    let zero = NgramConfig {
        limits: FitLimits {
            max_valid_tokens: Some(TokenCount::ZERO),
            ..limits()
        },
        ..config(Order::Bigram)
    };
    assert!(zero.validate().is_err(), "zero token bound");
    let huge = NgramConfig {
        vocab_size: NonZeroU32::new(65_536).unwrap(),
        ..config(Order::Bigram)
    };
    assert!(
        matches!(
            huge.validate(),
            Err(StatisticalError::Config(
                "vocabulary must leave room for 16-bit token ids"
            ))
        ),
        "{huge:?}"
    );
    assert!(config(Order::Unigram).validate().is_ok());
    assert_eq!(Order::ALL.map(Order::n), [1, 2, 3]);
    assert_eq!(Order::Trigram.history_len(), 2);
    let serde = serde_json::to_string(&Order::Trigram).unwrap();
    assert_eq!(serde, "\"trigram\"", "orders serialise in snake case");
}

#[test]
fn publish_reload_round_trip_refuses_corruption() {
    let documents = [doc(&[A, B, C]), doc(&[A, A]), doc(&[B, C, A, B])];
    let root = tempfile::tempdir().unwrap();
    let mut train = Fixture::new(b"train", Split::Train, &documents, 2, 5, false);
    let mut last = None;
    for order in Order::ALL {
        let counts = NgramCounts::fit(&mut train, &0, &config(order), allow()).unwrap();
        let pending = counts.stage(root.path()).unwrap();
        assert!(
            !pending.publication().path.exists(),
            "staged counts stay private before the fence"
        );
        let published = pending.publish().unwrap();
        assert_eq!(
            published.path.file_name().unwrap().to_str().unwrap(),
            published.digest.to_string(),
            "directory name is the manifest digest"
        );
        assert_eq!(published.manifest.format, COUNTS_FORMAT);
        assert_eq!(
            published.manifest.facts,
            *counts.facts(),
            "manifest carries the fit facts"
        );
        let manifest_len = std::fs::metadata(published.path.join("manifest.json"))
            .unwrap()
            .len();
        assert_eq!(
            published.bytes,
            published.manifest.counts.bytes + manifest_len,
            "storage is reported exactly"
        );
        assert!(
            counts.resident_bytes() > 0,
            "compact table memory is reported"
        );

        let loaded = NgramCounts::load(&published.path).unwrap();
        assert_eq!(loaded.facts(), counts.facts(), "reload restores the facts");
        for (history, target) in [(&[BOS][..], A), (&[A, B], C), (&[B, C], A), (&[C, A], B)] {
            let visible = &history[history.len().saturating_sub(order.history_len())..];
            assert_eq!(
                loaded.probability(visible, target).unwrap(),
                counts.probability(visible, target).unwrap(),
                "reload restores every density for {visible:?} -> {target}"
            );
        }
        loaded.check_config(&config(order)).unwrap();
        let mut other = config(order);
        other.alpha = 0.5;
        assert!(
            matches!(
                loaded.check_config(&other),
                Err(StatisticalError::Provenance(_))
            ),
            "smoothing is bound to the artefact"
        );
        let mut shifted = config(order);
        shifted.order = if order == Order::Trigram {
            Order::Bigram
        } else {
            Order::Trigram
        };
        assert!(
            loaded.check_config(&shifted).is_err(),
            "order is bound to the artefact"
        );

        let again = NgramCounts::fit(&mut train, &0, &config(order), allow())
            .unwrap()
            .publish(root.path())
            .unwrap();
        assert_eq!(
            again.manifest.counts, published.manifest.counts,
            "counts bytes depend only on stream and order"
        );
        assert_ne!(
            again.digest, published.digest,
            "manifest identity includes model id and timing"
        );
        last = Some(published);
    }
    let published = last.unwrap();
    let counts_path = published.path.join("counts.lnc");
    let original = std::fs::read(&counts_path).unwrap();

    let end = original.len() - 1;
    let mut broken = original.clone();
    broken[end] ^= 0xff;
    std::fs::write(&counts_path, broken).unwrap();
    assert!(matches!(
        NgramCounts::load(&published.path),
        Err(StatisticalError::Invalid(
            "counts context total disagrees with its entries"
        ))
    ));

    let mut adjusted = original.clone();
    // Keep the table structurally valid but change one total and its count.
    // Header: magic(4), version(4), order(1), vocab(4), contexts(8).
    let total = 21 + 8;
    let first_count = 21 + 20 + 2;
    for offset in [total, first_count] {
        let bytes = &mut adjusted[offset..offset + 8];
        let value = u64::from_le_bytes((&*bytes).try_into().unwrap()) + 1;
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&counts_path, &adjusted).unwrap();
    let error = NgramCounts::load(&published.path).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Invalid("counts checksum or trailing bytes")
        ),
        "{error}"
    );

    std::fs::write(&counts_path, &original[..end]).unwrap();
    let error = NgramCounts::load(&published.path).unwrap_err();
    assert!(
        matches!(error, StatisticalError::Invalid("counts length mismatch")),
        "{error}"
    );
    std::fs::write(&counts_path, &original).unwrap();
    NgramCounts::load(&published.path).unwrap();

    let manifest_path = published.path.join("manifest.json");
    let manifest = std::fs::read_to_string(&manifest_path).unwrap();
    let tampered = manifest.replace("\"alpha\":1.0", "\"alpha\":0.5");
    assert_ne!(
        tampered, manifest,
        "fixture manifest must contain the smoothing value"
    );
    std::fs::write(&manifest_path, &tampered).unwrap();
    let error = NgramCounts::load(&published.path).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Invalid("manifest checksum mismatch")
        ),
        "{error}"
    );
    std::fs::write(&manifest_path, &manifest).unwrap();

    let renamed = root.path().join("0".repeat(64));
    std::fs::rename(&published.path, &renamed).unwrap();
    let error = NgramCounts::load(&renamed).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Invalid("manifest checksum mismatch")
        ),
        "{error}"
    );
    let loose = root.path().join("baseline");
    std::fs::rename(&renamed, &loose).unwrap();
    let error = NgramCounts::load(&loose).unwrap_err();
    assert!(
        matches!(
            error,
            StatisticalError::Invalid("counts directory is not a published manifest digest")
        ),
        "{error}"
    );
    std::fs::rename(&loose, &published.path).unwrap();

    assert_eq!(
        NgramCounts::load(&published.path).unwrap().facts(),
        &published.manifest.facts,
        "restored artefact loads again"
    );
}

#[test]
fn count_file_structure_is_validated_beyond_its_checksum() {
    let mut train = Fixture::new(b"train", Split::Train, &[doc(&[A, B, C])], 1, 5, false);
    let counts = NgramCounts::fit(&mut train, &0, &config(Order::Trigram), allow()).unwrap();
    let mut file = Vec::new();
    counts
        .table
        .write_to(Order::Trigram, VOCAB, &mut file)
        .unwrap();
    let len = file.len() as u64;
    let read = |bytes: &[u8], order: Order, vocab: u32| {
        Table::read_from(&mut Cursor::new(bytes), bytes.len() as u64, order, vocab)
    };
    assert!(
        read(&file, Order::Trigram, VOCAB).is_ok(),
        "written table reads back"
    );
    assert_eq!(
        read(&file, Order::Trigram, VOCAB).unwrap(),
        counts.table,
        "round trip is exact"
    );
    assert!(
        read(&file, Order::Bigram, VOCAB).is_err(),
        "order is bound into the header"
    );
    assert!(
        read(&file, Order::Trigram, 301).is_err(),
        "vocabulary is bound into the header"
    );
    assert!(
        read(&file[..len as usize - 1], Order::Trigram, VOCAB).is_err(),
        "truncation is refused"
    );
    let mut trailing = file.clone();
    trailing.push(0);
    assert!(
        read(&trailing, Order::Trigram, VOCAB).is_err(),
        "trailing bytes are refused"
    );

    // Last eight bytes are the last entry's count.
    let mut zero = file.clone();
    zero[len as usize - 8..].fill(0);
    assert!(
        read(&zero, Order::Trigram, VOCAB).is_err(),
        "zero counts are refused"
    );

    // First context total sits right after the 21-byte header.
    let mut inflated = file.clone();
    inflated[29] ^= 0x01;
    assert!(
        read(&inflated, Order::Trigram, VOCAB).is_err(),
        "stored totals must match their entries"
    );

    let mut magic = file.clone();
    magic[0] = b'X';
    assert!(
        read(&magic, Order::Trigram, VOCAB).is_err(),
        "magic is checked"
    );
}

#[test]
fn generation_is_seeded_bounded_and_renormalised() {
    let documents: Vec<_> = [A, B, B, C, C, C]
        .iter()
        .map(|&token| doc(&[token]))
        .collect();
    let tokenizer = byte_tokenizer("abc");
    let mut train = Fixture::new(b"train", Split::Train, &documents, 2, 3, false);
    let bigram = NgramCounts::fit(
        &mut train,
        &0,
        &config_with(Order::Bigram, MIN_VOCAB_SIZE as u32),
        allow(),
    )
    .unwrap();
    let options = |mode, seed, max| GenerationOptions {
        mode,
        seed,
        max_new_tokens: nzu(max),
    };

    let greedy = generate(
        &bigram,
        &tokenizer,
        &[BOS],
        options(GenerationMode::Greedy, 0, 10),
        allow(),
    )
    .unwrap();
    assert_eq!(
        greedy.token_ids,
        vec![C, EOS],
        "greedy picks the most frequent continuation then EOS"
    );
    assert_eq!(greedy.stop, GenerationStop::EndToken);
    assert_eq!(greedy.text, "c", "EOS contributes no text");
    // Six BOS targets add to the 258 allowed IDs. Three C targets all end in EOS.
    assert_relative_eq!(
        greedy.sum_log_probability,
        (4.0 / 264.0f64).ln() + (4.0 / 261.0f64).ln(),
        epsilon = 1e-12
    );

    let first = generate(
        &bigram,
        &tokenizer,
        &[C],
        options(GenerationMode::Sample, 7, 64),
        allow(),
    )
    .unwrap();
    let again = generate(
        &bigram,
        &tokenizer,
        &[C],
        options(GenerationMode::Sample, 7, 64),
        allow(),
    )
    .unwrap();
    assert_eq!(
        first.token_ids, again.token_ids,
        "the same seed reproduces the sample"
    );
    assert_eq!(first.text, again.text);
    let other = generate(
        &bigram,
        &tokenizer,
        &[C],
        options(GenerationMode::Sample, 8, 64),
        allow(),
    )
    .unwrap();
    assert_ne!(
        first.token_ids, other.token_ids,
        "another seed changes the sample"
    );
    assert!(first.token_ids.len() <= 64, "completion is bounded");
    assert!(
        first.sum_log_probability.is_finite() && first.sum_log_probability < 0.0,
        "log probabilities are finite and negative"
    );
    assert!(
        first
            .tokens_per_second
            .is_some_and(|rate| rate.is_finite() && rate > 0.0),
        "inference performance is measured"
    );

    // Context BOS: masses a 2, b 3, c 4 against 255 unseen allowed ids of mass 1 each.
    let mut observed = BTreeMap::new();
    for seed in 0..20_000u64 {
        let sample = generate(
            &bigram,
            &tokenizer,
            &[BOS],
            options(GenerationMode::Sample, seed, 1),
            allow(),
        )
        .unwrap();
        assert_eq!(sample.token_ids.len(), 1, "one-token bound");
        *observed.entry(sample.token_ids[0]).or_insert(0) += 1;
    }
    for (token, mass) in [(A, 2.0_f64), (B, 3.0), (C, 4.0)] {
        let expected = 20_000.0 * mass / 264.0;
        let sigma = (20_000.0 * (mass / 264.0) * (1.0 - mass / 264.0)).sqrt();
        let seen = observed.get(&token).copied().unwrap_or(0) as f64;
        assert!(
            (seen - expected).abs() < 6.0 * sigma + 1.0,
            "token {token}: observed {seen}, expected {expected}"
        );
    }
    let seen_total: u64 = observed.values().sum();
    assert_eq!(seen_total, 20_000, "every sample is accounted for");
    for seed in 0..500u64 {
        let sample = generate(
            &bigram,
            &tokenizer,
            &[A],
            options(GenerationMode::Sample, seed, 8),
            allow(),
        )
        .unwrap();
        assert!(
            sample
                .token_ids
                .iter()
                .all(|&token| token < 256 || token == EOS || token == SpecialToken::Sep.id()),
            "disallowed controls are never selected: {:?}",
            sample.token_ids
        );
    }

    let mut calls = 0;
    let stopping = || {
        calls += 1;
        Ok(if calls == 1 {
            Control::Continue
        } else {
            Control::Stop(StopReason::Cancelled)
        })
    };
    let partial = generate(
        &bigram,
        &tokenizer,
        &[BOS],
        options(GenerationMode::Greedy, 0, 10),
        stopping,
    )
    .unwrap();
    assert_eq!(
        partial.stop,
        GenerationStop::Stopped(StopReason::Cancelled),
        "permit stop ends generation"
    );
    assert_eq!(
        partial.token_ids,
        vec![C],
        "tokens before the stop are reported"
    );
    assert_eq!(partial.text, "c");
    let denied = generate(
        &bigram,
        &tokenizer,
        &[BOS],
        options(GenerationMode::Greedy, 0, 10),
        || Ok(Control::Stop(StopReason::Budget)),
    )
    .unwrap();
    assert_eq!(
        denied.token_ids,
        Vec::<u16>::new(),
        "a stop before the first token yields no tokens"
    );
    assert_eq!(denied.stop, GenerationStop::Stopped(StopReason::Budget));
    let failing = || Err::<Control, CallbackError>(std::io::Error::other("ledger").into());
    assert!(matches!(
        generate(
            &bigram,
            &tokenizer,
            &[BOS],
            options(GenerationMode::Greedy, 0, 10),
            failing
        ),
        Err(StatisticalError::Callback(_))
    ));

    assert!(matches!(
        generate(
            &bigram,
            &tokenizer,
            &[],
            options(GenerationMode::Greedy, 0, 1),
            allow()
        ),
        Err(StatisticalError::Config(
            "generation prompt must contain at least one token"
        ))
    ));
    assert!(matches!(
        generate(
            &bigram,
            &tokenizer,
            &[MIN_VOCAB_SIZE as u16],
            options(GenerationMode::Greedy, 0, 1),
            allow()
        ),
        Err(StatisticalError::Config(
            "prompt token outside the fitted vocabulary"
        ))
    ));
    let larger = BpeTokenizer::train(
        &["abcabcabc"],
        MIN_VOCAB_SIZE + 1,
        PretokenizerProfile::LillmDefault,
    )
    .unwrap();
    assert!(
        matches!(
            generate(
                &bigram,
                &larger,
                &[BOS],
                options(GenerationMode::Greedy, 0, 1),
                allow()
            ),
            Err(StatisticalError::Provenance(_))
        ),
        "tokenizer must share the fitted vocabulary"
    );
}

#[test]
fn comparison_requires_identical_coverage() {
    let report = |valid: u64| EvaluationReport {
        sum_nll: 3.0,
        valid_tokens: TokenCount::new(valid),
        processed_tokens: TokenCount::new(4),
        correct_tokens: TokenCount::new(1),
        cross_entropy: 1.0,
        perplexity: Some(std::f64::consts::E),
        text_sum_nll: Some(3.0),
        raw_bytes: Some(2),
        bits_per_byte: Some(2.0),
        raw_coverage: Some(Sha256Digest::of(b"coverage")),
        batches: 1,
        exhausted: true,
        loop_count: None,
    };
    let neural = report(3);
    assert!(
        compare(&neural, &report(3)).is_ok(),
        "identical coverage compares"
    );
    let comparison = compare(&neural, &report(3)).unwrap();
    assert_relative_eq!(comparison.neural_minus_statistical_ce, 0.0, epsilon = 1e-12);
    assert_relative_eq!(
        comparison.neural_minus_statistical_bpb.unwrap(),
        0.0,
        epsilon = 1e-12
    );
    let mut statistical = report(3);
    statistical.cross_entropy = 2.5;
    statistical.bits_per_byte = Some(1.5);
    assert_relative_eq!(
        compare(&neural, &statistical)
            .unwrap()
            .neural_minus_statistical_ce,
        -1.5,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        compare(&neural, &statistical)
            .unwrap()
            .neural_minus_statistical_bpb
            .unwrap(),
        0.5,
        epsilon = 1e-12
    );

    for (field, mismatch) in [
        ("valid", Mismatch::ValidTokens),
        ("processed", Mismatch::ProcessedTokens),
        ("batches", Mismatch::Batches),
        ("exhausted", Mismatch::Exhausted),
        ("bytes", Mismatch::RawBytes),
        ("coverage", Mismatch::RawCoverage),
    ] {
        let mut other = report(3);
        match field {
            "valid" => other.valid_tokens = TokenCount::new(4),
            "processed" => other.processed_tokens = TokenCount::new(5),
            "batches" => other.batches = 2,
            "exhausted" => other.exhausted = false,
            "bytes" => other.raw_bytes = Some(3),
            "coverage" => other.raw_coverage = Some(Sha256Digest::of(b"other")),
            _ => unreachable!(),
        }
        assert_eq!(compare(&neural, &other), Err(mismatch), "{field}");
    }
}

#[test]
fn fixture_shards_share_the_neural_held_out_coverage() {
    let tmp = tempfile::tempdir().unwrap();
    let corpus = import_fixture(&tmp.path().join("corpus")).unwrap();
    let tokenizer = corpus
        .train_tokenizer(MIN_VOCAB_SIZE, PretokenizerProfile::LillmDefault)
        .unwrap();
    let train_shards = build_shards(
        &tmp.path().join("train"),
        &corpus,
        &tokenizer,
        Split::Train,
        BuildOptions::default(),
    )
    .unwrap();
    let valid_shards = build_shards(
        &tmp.path().join("valid"),
        &corpus,
        &tokenizer,
        Split::Validation,
        BuildOptions::default(),
    )
    .unwrap();
    let plan = BatchConfig {
        rows: nzu(2),
        sequence_len: nzu(32),
        seed: 7,
        epochs: nzu(1),
    };
    let vocab = NonZeroU32::new(tokenizer.vocab_size() as u32).unwrap();
    let root = tmp.path().join("baselines");
    std::fs::create_dir(&root).unwrap();

    let mut reports = Vec::new();
    for order in Order::ALL {
        let mut train = ShardSource::new(
            ShardSet::open(&tmp.path().join("train")).unwrap(),
            plan,
            &tokenizer,
        )
        .unwrap();
        let start = train.start();
        let cfg = NgramConfig {
            model_id: Uuid::now_v7(),
            order,
            alpha: 1.0,
            vocab_size: vocab,
            limits: FitLimits {
                max_rows: nz(2),
                ..limits()
            },
        };
        let counts = NgramCounts::fit(&mut train, &start, &cfg, allow()).unwrap();
        let facts = counts.facts();
        assert_eq!(
            facts.stop,
            FitStop::Exhausted,
            "the whole eligible training stream is fitted"
        );
        assert_eq!(facts.split, Split::Train);
        let exposure = facts.exposure.as_ref().unwrap();
        assert_eq!(
            exposure.split,
            Split::Train,
            "production source attests the training split"
        );
        assert_eq!(
            exposure.valid_targets, facts.valid_targets,
            "counted events equal the source's committed exposure"
        );
        assert_eq!(
            exposure.eligible_raw_targets.get() + exposure.eligible_documents,
            facts.valid_targets.get(),
            "every raw target and every EOS is one event"
        );
        assert_eq!(
            facts.data.dataset,
            Sha256Digest::from(train_shards.digest()),
            "fit records the shard manifest identity"
        );
        let published = counts.publish(&root).unwrap();
        let loaded = NgramCounts::load(&published.path).unwrap();
        assert_eq!(
            loaded.facts().entries,
            facts.entries,
            "reload restores the table size"
        );

        let mut valid = ShardSource::new(
            ShardSet::open(&tmp.path().join("valid")).unwrap(),
            plan,
            &tokenizer,
        )
        .unwrap();
        let held_out = valid.start();
        let outcome = evaluate(&loaded, &mut valid, &held_out, options(4, 2), allow()).unwrap();
        let ScoredOutcome::Complete(scored) = outcome else {
            panic!("must complete")
        };
        assert_eq!(scored.role, EvaluationRole::HeldOut);
        assert!(
            scored.report.bits_per_byte.is_some(),
            "production source carries byte provenance"
        );
        assert!(
            scored.report.raw_coverage.is_some(),
            "coverage digest is reported"
        );
        assert!(
            scored.report.cross_entropy < scored.uniform.cross_entropy,
            "{order:?} must beat uniform on held-out text"
        );
        reports.push((counts, scored));
    }

    // The neural evaluator over the same source and cursor produces the same coverage.
    let architecture = ModelConfig::from_toml_str("schema_version=1\nfamily=\"dense\"\n[shape]\nvocab_size=263\nd_model=8\nn_layers=1\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=32\n[shape.mlp]\nhidden=12\n").unwrap();
    let device = Device::flex();
    let model = Model::new(&architecture, &InitConfig::default(), &device).unwrap();
    let mut valid = ShardSource::new(valid_shards, plan, &tokenizer).unwrap();
    let held_out = valid.start();
    let neural = crate::evaluation::evaluate(
        &model,
        &device,
        &mut valid,
        &held_out,
        options(4, 2),
        || Ok(Control::Continue),
    )
    .unwrap();
    let EvaluationOutcome::Complete(neural) = neural else {
        panic!("neural evaluation must complete")
    };
    let statistical = &reports[2].1.report;
    assert_eq!(
        neural.raw_coverage, statistical.raw_coverage,
        "identical natural target bytes"
    );
    assert_eq!(
        neural.raw_bytes, statistical.raw_bytes,
        "identical natural byte denominators"
    );
    assert_eq!(
        neural.valid_tokens, statistical.valid_tokens,
        "identical scored targets including EOS"
    );
    let comparison = compare(&neural, statistical).unwrap();
    assert!(comparison.neural_minus_statistical_ce.is_finite());
    assert_eq!(
        serde_json::to_value(comparison).unwrap()["neural"]["valid_tokens"],
        serde_json::to_value(statistical).unwrap()["valid_tokens"],
        "comparison keeps both reports"
    );
}

fn dummy_facts(order: Order, alpha: f64, vocab: u32) -> FitFacts {
    FitFacts {
        model_id: Uuid::now_v7(),
        software_version: "test".into(),
        order,
        alpha,
        vocab_size: vocab,
        data: DataIdentity {
            dataset: Sha256Digest::of(b"d"),
            tokenizer: Sha256Digest::of(b"t"),
        },
        split: Split::Train,
        exposure: None,
        cursor: serde_json::Value::Null,
        valid_targets: TokenCount::new(1),
        batches: 1,
        elapsed_ms: 0,
        contexts: 1,
        entries: 1,
        stop: FitStop::Exhausted,
    }
}

proptest! {
    #[test]
    fn probabilities_match_an_independent_oracle_and_normalise(
        order in 0usize..3,
        alpha in 0.05f64..4.0,
        contexts in prop::collection::vec((any::<u64>(), 1u32..9), 1..8),
    ) {
        let order = Order::ALL[order];
        let vocab = 40u32;
        let mut builder = Builder::new(None);
        let mut oracle: BTreeMap<([u16; 2], u16), u64> = BTreeMap::new();
        let mut totals: BTreeMap<[u16; 2], u64> = BTreeMap::new();
        for (seed, width) in &contexts {
            let history = [(seed % u64::from(vocab)) as u16, ((seed / u64::from(vocab)) % u64::from(vocab)) as u16];
            let history = match order {
                Order::Unigram => [HISTORY_START; 2],
                Order::Bigram => [HISTORY_START, history[1]],
                Order::Trigram => history,
            };
            for k in 0..*width {
                let target = ((seed >> 8) % u64::from(vocab) + u64::from(k) * 7) % u64::from(vocab);
                builder.add(order, history, target as u16).unwrap();
                *oracle.entry((history, target as u16)).or_insert(0) += 1;
                *totals.entry(history).or_insert(0) += 1;
            }
        }
        let table = builder.finish().unwrap();
        let counts = NgramCounts { order, alpha, vocab_size: vocab, table, facts: dummy_facts(order, alpha, vocab) };
        prop_assert_eq!(counts.table.total_events(), totals.values().copied().try_fold(0u64, u64::checked_add), "Σ c(h) equals all counted events");
        for (&(history, target), &count) in &oracle {
            let visible: Vec<u16> = history[2 - order.history_len()..].to_vec();
            prop_assert_eq!(counts.count(&visible, target).unwrap(), count, "stored count");
            prop_assert_eq!(counts.context_total(&visible).unwrap(), totals[&history], "stored context total");
            let expected = (count as f64 + alpha) / (totals[&history] as f64 + alpha * f64::from(vocab));
            prop_assert_eq!(counts.probability(&visible, target).unwrap(), expected, "oracle density");
            prop_assert_eq!(counts.log_probability(&visible, target).unwrap(), expected.ln(), "oracle log loss");
        }
        for history in totals.keys().copied().chain([[39u16, 38u16], [HISTORY_START, 39u16]]) {
            let visible: Vec<u16> = history[2 - order.history_len()..].iter().copied().filter(|&id| id != HISTORY_START).collect();
            let sum: f64 = counts.probabilities(&visible).unwrap().iter().sum();
            prop_assert!((sum - 1.0).abs() < 1e-9, "normalised: {sum}");
            prop_assert_eq!(counts.probabilities(&visible).unwrap().len(), vocab as usize, "full support");
        }
    }
}
