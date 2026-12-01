#![allow(clippy::unwrap_used)]

use std::{
    collections::{BTreeMap, BTreeSet},
    num::{NonZeroU8, NonZeroU64},
    path::Path,
};

use super::*;
use crate::{
    curriculum::{load_difficulty, prepare_difficulty},
    dataset::{Corpus, Split, import_fixture},
    shards::{BuildOptions, build_shards},
    tokenizer::{MIN_VOCAB_SIZE, PretokenizerProfile},
};

fn fixture(root: &Path) -> (Corpus, BpeTokenizer, ShardSet) {
    let corpus = import_fixture(&root.join("corpus")).unwrap();
    let tokenizer = corpus
        .train_tokenizer(MIN_VOCAB_SIZE + 28, PretokenizerProfile::LillmDefault)
        .unwrap();
    let shards = build_shards(
        &root.join("train"),
        &corpus,
        &tokenizer,
        Split::Train,
        BuildOptions {
            max_shard_bytes: 2300,
            ..BuildOptions::default()
        },
    )
    .unwrap();
    (corpus, tokenizer, shards)
}

fn reopen(dir: &Path) -> ShardSet {
    ShardSet::open(&dir.join("train")).unwrap()
}

fn round_trip(cursor: &BatchCursor) -> BatchCursor {
    serde_json::from_slice(&serde_json::to_vec(cursor).unwrap()).unwrap()
}

#[test]
fn a35_full_source_two_epochs_exact_coordinates_bytes_and_legacy_resume() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let (corpus, tokenizer, shards) = fixture(dir);
    let mut documents = corpus.documents(Split::Train).unwrap();
    let mut expected = BTreeMap::new();
    let mut expected_bytes = 0;
    for (shard, record) in shards.manifest().shards.iter().enumerate() {
        for document in 0..record.documents as usize {
            let doc = documents.next().unwrap().unwrap();
            expected_bytes += doc.text.len() as u64;
            expected.insert(
                SourceDocument { shard, document },
                tokenizer.encode(&doc.text),
            );
        }
    }
    assert!(
        documents.next().is_none(),
        "training without a subset makes the entire training split eligible"
    );
    let expected_targets: usize = expected.values().map(Vec::len).sum();
    let config = BatchConfig {
        rows: NonZeroUsize::new(3).unwrap(),
        sequence_len: NonZeroUsize::new(41).unwrap(),
        seed: 208,
        epochs: NonZeroUsize::new(2).unwrap(),
    };
    let new_loader = || Batcher::with_sampling(reopen(dir), config, &tokenizer, None).unwrap();
    let mut legacy = Batcher::new(shards, config).unwrap();
    let (_, legacy_cursor) = legacy.next(&legacy.start()).unwrap().unwrap();
    let mut resumed = new_loader();
    let mut hydrated = round_trip(&legacy_cursor);
    assert!(
        hydrated.exposure().is_none(),
        "old cursor has no serialized exposure"
    );
    resumed.hydrate_cursor(&mut hydrated).unwrap();
    let mut loader = new_loader();
    let mut cursor = loader.start();
    let mut seen: [BTreeSet<_>; 2] = Default::default();
    let mut order: [Vec<_>; 2] = Default::default();
    let mut eos: [BTreeSet<_>; 2] = Default::default();
    let mut continuation = false;
    let mut mixed_row = false;
    let mut crossed_shards = false;
    let mut batch_ix = 0;
    while let Some((batch, next)) = loader.next(&cursor).unwrap() {
        let epoch = batch.exposure.epoch;
        let mut bytes = 0;
        for (i, span) in batch.source_spans.iter().enumerate() {
            let ids = &expected[&span.source];
            let len = span.raw_targets.len();
            let expected_input = if span.raw_targets.start == 0 {
                order[epoch].push(span.source);
                SpecialToken::Bos.id()
            } else {
                continuation = true;
                ids[span.raw_targets.start - 1]
            };
            assert_eq!(
                batch.input_ids[span.batch_offset],
                i32::from(expected_input),
                "document and window starts keep the correct input token"
            );
            assert_eq!(
                batch.position_ids[span.batch_offset], 0,
                "positions restart at each packed span"
            );
            for (slot, target) in span.raw_targets.clone().enumerate() {
                assert!(
                    seen[epoch].insert((span.source, target)),
                    "source positions cannot repeat before epoch exhaustion"
                );
                assert_eq!(
                    batch.target_ids[span.batch_offset + slot],
                    i32::from(ids[target]),
                    "shard position identifies the original encoded document"
                );
                bytes += tokenizer.token_bytes(ids[target]).unwrap().len() as u64;
            }
            if span.includes_eos {
                assert_eq!(
                    span.raw_targets.end,
                    ids.len(),
                    "only the document end can predict EOS"
                );
                assert_eq!(
                    batch.target_ids[span.batch_offset + len],
                    i32::from(SpecialToken::Eos.id()),
                    "EOS is valid but not raw content"
                );
                assert!(
                    eos[epoch].insert(span.source),
                    "EOS is predicted once per document per epoch"
                );
            }
            if let Some(previous) = i.checked_sub(1).map(|p| &batch.source_spans[p]) {
                crossed_shards |= span.source.shard != previous.source.shard;
                mixed_row |= span.source != previous.source
                    && span.batch_offset / batch.sequence_len
                        == previous.batch_offset / batch.sequence_len;
            }
        }
        assert_eq!(
            batch.exposure.raw_bytes,
            Some(bytes),
            "raw bytes exclude EOS, look-ahead copies and padding"
        );
        if batch_ix == 0 {
            assert_eq!(
                hydrated, next,
                "legacy resume reconstructs the exact partial cursor exposure"
            );
            assert_eq!(
                loader.next(&cursor).unwrap(),
                Some((batch.clone(), next.clone())),
                "discarded work replays without incrementing committed exposure"
            );
        } else {
            assert_eq!(
                resumed.next(&hydrated).unwrap(),
                Some((batch.clone(), next.clone())),
                "legacy continuation reproduces every batch and exposure"
            );
            hydrated = next.clone();
        }
        if next.epoch() != cursor.epoch() && next.epoch() == 1 {
            assert_eq!(
                next.exposure().unwrap().unique_raw_bytes,
                Some(expected_bytes),
                "one epoch covers the exact original UTF-8 bytes"
            );
            resumed = new_loader();
            hydrated = round_trip(&next);
        }
        batch_ix += 1;
        cursor = next;
    }
    assert!(
        continuation && mixed_row && crossed_shards,
        "fixture covers continuations, packed document boundaries and cross-shard batches"
    );
    assert_eq!(
        seen[0], seen[1],
        "both epochs consume the same raw coordinates"
    );
    assert_eq!(
        seen[0].len(),
        expected_targets,
        "every training position appears in the first epoch"
    );
    assert_eq!(
        eos[0].len(),
        expected.len(),
        "every document exhausts in the first epoch"
    );
    assert_eq!(
        eos[0], eos[1],
        "every epoch covers the whole eligible source"
    );
    assert_ne!(
        order[0], order[1],
        "the next epoch reshuffles rather than replaying its predecessor"
    );
    let totals = loader.exposure_at(&cursor).unwrap();
    assert_eq!(
        totals.distinct_documents,
        expected.len() as u64,
        "distinct documents do not rise on repeat exposure"
    );
    assert_eq!(
        totals.unique_raw_targets.get(),
        expected_targets as u64,
        "unique denominator excludes synthetic controls"
    );
    assert_eq!(
        totals.repeated_raw_targets, totals.unique_raw_targets,
        "one full epoch of raw targets repeats"
    );
    assert_eq!(
        totals.raw_byte_exposures,
        Some(2 * expected_bytes),
        "raw bytes across both epochs"
    );
    assert_eq!(
        totals.valid_targets.get(),
        2 * (expected_targets + expected.len()) as u64,
        "valid loss retains one EOS per document and epoch"
    );
    assert!(
        (totals.effective_token_epochs() - 2.0).abs() < f64::EPSILON,
        "effective epochs use raw targets as the denominator"
    );
}

#[derive(Default)]
struct Windows {
    values: BTreeMap<Vec<i32>, usize>,
    order: [Vec<SourceDocument>; 2],
}

impl Windows {
    fn add(&mut self, batch: &PackedBatch) {
        for span in &batch.source_spans {
            if span.raw_targets.start == 0 {
                self.order[batch.exposure.epoch].push(span.source);
            }
        }
        for (input, target) in batch
            .input_ids
            .chunks(batch.sequence_len)
            .zip(batch.target_ids.chunks(batch.sequence_len))
        {
            let key = input.iter().chain(target).copied().collect();
            *self.values.entry(key).or_default() += 1;
        }
    }
}

#[test]
fn a36_curriculum_resume_transition_and_fixed_window_multiset() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let (corpus, tokenizer, shards) = fixture(dir);
    let cache = dir.join("difficulty");
    let buckets = NonZeroU8::new(4).unwrap();
    let fit = prepare_difficulty(&cache, &corpus, &shards, buckets, &mut || Ok(())).unwrap();
    let expected_histogram = fit.metadata().bucket_counts.clone();
    let config = BatchConfig {
        rows: NonZeroUsize::MIN,
        sequence_len: NonZeroUsize::new(17).unwrap(),
        seed: 208,
        epochs: NonZeroUsize::new(2).unwrap(),
    };
    let with_curriculum = |horizon| {
        let shards = reopen(dir);
        let fit = load_difficulty(&cache, &shards, buckets).unwrap();
        Batcher::with_fixed_windows(
            shards,
            config,
            &tokenizer,
            Some(CurriculumPlan::new(fit, horizon)),
        )
        .unwrap()
    };
    let mut curriculum = with_curriculum(NonZeroU64::MIN);
    let mut plain = Batcher::with_fixed_windows(shards, config, &tokenizer, None).unwrap();
    let mut control_cursor = plain.start();
    let mut control = Windows::default();
    while let Some((batch, next)) = plain.next(&control_cursor).unwrap() {
        control.add(&batch);
        control_cursor = next;
    }
    let mut cursor = curriculum.start();
    let mut experiment = Windows::default();
    let mut transition = false;
    let mut partial = false;
    let mut batch_ix = 0;
    while let Some((batch, next)) = curriculum.next(&cursor).unwrap() {
        experiment.add(&batch);
        let before = cursor.exposure().unwrap().curriculum.unwrap();
        let after = next.exposure().unwrap().curriculum.unwrap();
        if batch_ix == 0 {
            let exposure = next.exposure().unwrap();
            assert!(
                exposure.unique_raw_targets < exposure.eligible_raw_targets,
                "a bounded run must report partial realised coverage"
            );
            assert_eq!(
                exposure.distinct_documents, 1,
                "a partly consumed document has been encountered"
            );
            let span = &batch.source_spans[0];
            assert_eq!(
                span.bucket,
                Some(0),
                "first selection is from the easiest nonempty bucket"
            );
            assert!(
                exposure.buckets[0].raw_targets > TokenCount::ZERO,
                "realised histogram counts emitted raw positions"
            );
            assert!(
                with_curriculum(NonZeroU64::new(2).unwrap())
                    .validate_cursor(&next)
                    .is_err(),
                "the warmup budget belongs to the immutable batch plan"
            );
            partial = !span.includes_eos && !after.uniform;
            curriculum = with_curriculum(NonZeroU64::MIN);
            let (replay, replay_next) = curriculum.next(&round_trip(&cursor)).unwrap().unwrap();
            assert_eq!(
                (replay, replay_next),
                (batch.clone(), next.clone()),
                "first-window replay exactly restores curriculum choice and exposure"
            );
        }
        if !before.uniform && after.uniform {
            transition = true;
            assert!(
                batch.source_spans.last().unwrap().includes_eos,
                "the already-selected document is finished, not split by the warmup budget"
            );
            assert_eq!(
                after.open_buckets,
                buckets.get(),
                "the globally shuffled remainder can draw from all buckets"
            );
            let mut reopened = with_curriculum(NonZeroU64::MIN);
            assert_eq!(
                reopened.next(&round_trip(&next)).unwrap(),
                curriculum.next(&next).unwrap(),
                "resume exactly at the global remainder matches uninterrupted selection"
            );
            curriculum = reopened;
        }
        cursor = round_trip(&next);
        batch_ix += 1;
    }
    assert!(
        partial && transition,
        "fixture checks resume across both a warmup continuation and an exact transition"
    );
    assert_eq!(
        experiment.values, control.values,
        "every fixed input/target window occurs with exactly the same multiplicity"
    );
    assert_ne!(
        experiment.order[0], control.order[0],
        "curriculum changes first-epoch document order"
    );
    assert_eq!(
        experiment.order[1], control.order[1],
        "following epochs revert to the ordinary shuffle"
    );
    let actual = curriculum.exposure_at(&cursor).unwrap();
    let expected = plain.exposure_at(&control_cursor).unwrap();
    assert_eq!(
        (
            actual.valid_targets,
            actual.raw_target_exposures,
            actual.raw_byte_exposures
        ),
        (
            expected.valid_targets,
            expected.raw_target_exposures,
            expected.raw_byte_exposures
        ),
        "order-only controls have matched valid tokens, raw positions and bytes"
    );
    assert_eq!(
        actual
            .buckets
            .iter()
            .map(|b| b.documents_started)
            .collect::<Vec<_>>(),
        expected_histogram.iter().map(|n| 2 * n).collect::<Vec<_>>(),
        "no difficulty bucket drops or duplicates documents at transition"
    );
}
