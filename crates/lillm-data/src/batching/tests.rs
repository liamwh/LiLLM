#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use super::*;
use crate::{
    dataset::{Split, import_fixture},
    shards::{BuildOptions, build_shards},
    tokenizer::{MIN_VOCAB_SIZE, PretokenizerProfile},
};

#[test]
fn document_cap_rejects_oversize_held_out_before_manifest_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let corpus = import_fixture(&tmp.path().join("corpus")).unwrap();
    let model = corpus
        .train_tokenizer(MIN_VOCAB_SIZE, PretokenizerProfile::LillmDefault)
        .unwrap();
    let path = tmp.path().join("shards");
    let result = build_shards(
        &path,
        &corpus,
        &model,
        Split::Test,
        BuildOptions {
            max_document_tokens: Some(3),
            ..BuildOptions::default()
        },
    );
    assert!(result.is_err_and(|error| error.to_string().contains("exceeding max_document_tokens")));
    assert!(
        !path.join("manifest.json").exists(),
        "no partial held-out manifest"
    );
}

#[test]
fn packed_pairs_cover_every_document_once_and_resume_across_shards() {
    let tmp = tempfile::tempdir().unwrap();
    let corpus = import_fixture(&tmp.path().join("corpus")).unwrap();
    let model = corpus
        .train_tokenizer(MIN_VOCAB_SIZE, PretokenizerProfile::LillmDefault)
        .unwrap();
    let path = tmp.path().join("shards");
    let set = build_shards(
        &path,
        &corpus,
        &model,
        Split::Test,
        BuildOptions {
            max_shard_bytes: 4096,
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert!(
        set.manifest().shards.len() > 1,
        "fixture must cross a shard boundary"
    );
    let mut expected = BTreeMap::<(i32, i32), usize>::new();
    for doc in corpus.documents(Split::Test).unwrap() {
        let doc = doc.unwrap();
        let mut previous = i32::from(SpecialToken::Bos.id());
        for id in doc
            .text
            .bytes()
            .map(i32::from)
            .chain([i32::from(SpecialToken::Eos.id())])
        {
            *expected.entry((previous, id)).or_default() += 1;
            previous = id;
        }
    }
    let config = BatchConfig {
        rows: NonZeroUsize::new(4).unwrap(),
        sequence_len: NonZeroUsize::new(17).unwrap(),
        seed: 208,
        epochs: NonZeroUsize::MIN,
    };
    let mut loader = Batcher::new(set, config).unwrap();
    let mut cursor = loader.start();
    let (first, next) = loader.next(&cursor).unwrap().unwrap();
    assert_eq!(
        loader.next(&cursor).unwrap(),
        Some((first.clone(), next.clone())),
        "retry before cursor commit must replay the same batch"
    );
    let resumed: BatchCursor = serde_json::from_slice(&serde_json::to_vec(&next).unwrap()).unwrap();
    let reopened = ShardSet::open(&path).unwrap();
    let other = Batcher::new(
        ShardSet::open(&path).unwrap(),
        BatchConfig {
            seed: 209,
            ..config
        },
    )
    .unwrap();
    assert!(
        other.validate_cursor(&resumed).is_err(),
        "foreign seed must invalidate resume"
    );
    let mut prefetched = Batcher::new(reopened, config)
        .unwrap()
        .prefetch(resumed, NonZeroUsize::MIN)
        .unwrap();
    let mut actual = BTreeMap::<(i32, i32), usize>::new();
    let mut padding = 0;
    while let Some((batch, next)) = loader.next(&cursor).unwrap() {
        if cursor != loader.start() {
            assert_eq!(
                prefetched.next().unwrap().unwrap(),
                (batch.clone(), next.clone()),
                "bounded prefetch must preserve resume ordering"
            );
        }
        for (i, &segment) in batch.segment_ids.iter().enumerate() {
            if segment < 0 {
                padding += 1;
                assert!(!batch.loss_mask[i], "padding must not produce targets");
            } else {
                let a = batch.input_ids[i];
                let b = batch.target_ids[i];
                *actual.entry((a, b)).or_default() += 1;
                assert!(
                    batch.loss_mask[i],
                    "every adjacent in-document pair must train"
                );
                if i % batch.sequence_len == 0 || batch.segment_ids[i - 1] != segment {
                    assert_eq!(
                        batch.position_ids[i], 0,
                        "positions restart on every segment"
                    );
                } else {
                    assert_eq!(
                        batch.position_ids[i],
                        batch.position_ids[i - 1] + 1,
                        "positions advance within segments"
                    );
                }
            }
        }
        cursor = next;
    }
    assert_eq!(
        actual, expected,
        "shift must include EOS without loss or duplication of pairs at document, window and shard boundaries"
    );
    assert!(padding > 0, "fixture exercises the final partial window");
    assert!(
        prefetched.next().is_none(),
        "prefetch terminates at the same cursor"
    );
}
