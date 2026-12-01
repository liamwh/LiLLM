#![allow(clippy::unwrap_used)]

use super::*;
use crate::{
    dataset::import_fixture,
    shards::{BuildOptions, build_shards},
    tokenizer::{MIN_VOCAB_SIZE, PretokenizerProfile},
};

#[test]
fn difficulty_signal_fixture_covers_segmentation_and_lzss_overhead() {
    let mut lz = Lzss::default();
    assert_eq!(
        signals("Hi hi! A-b.", &mut lz)[..3],
        [2_000_000, 1_500_000, 1_000_000],
        "alphanumeric runs, equal-weight sentences and case-sensitive vocabulary"
    );
    assert_eq!(
        signals("!", &mut lz),
        [0, 0, 0, 1_000_000],
        "wordless, short documents have defined neutral compression"
    );
    assert_eq!(
        signals("é", &mut lz),
        [1_000_000, 1_000_000, 250_000, 1_000_000],
        "word length counts scalars and a single word uses the lexical floor"
    );
    assert_eq!(
        lz.encoded_len(b"aaaaaaaa"),
        4,
        "one flag, one literal and one overlapping match"
    );
    assert_eq!(
        lz.encoded_len(b"abcdefgh"),
        9,
        "one flag and eight literals"
    );
    assert_eq!(
        lz.encoded_len(b"aaaaaaaa"),
        4,
        "the preceding document does not supply matches"
    );
}

#[test]
fn difficulty_quantiles_keep_ties_empty_buckets_and_single_bucket_deterministic() {
    let (bounds, counts, records) = bucket_scores(&[8, 2, 8, 2], NonZeroU8::new(4).unwrap());
    assert_eq!(bounds, [2, 2, 8], "upper-inclusive nearest-rank cuts");
    assert_eq!(
        counts,
        [2, 0, 2, 0],
        "tied scores share the lowest matching bucket"
    );
    assert_eq!(
        records.iter().map(|r| r.bucket).collect::<Vec<_>>(),
        [2, 0, 2, 0],
        "record order remains source order"
    );
    let (bounds, counts, _) = bucket_scores(&[0, 0], NonZeroU8::MIN);
    assert!(bounds.is_empty(), "the sole bucket has no cut");
    assert_eq!(counts, [2], "degenerate scores remain eligible");
    let (_, counts, records) = bucket_scores(&[], NonZeroU8::new(3).unwrap());
    assert!(
        records.is_empty() && counts == [0, 0, 0],
        "no ordinal is invented for empty input"
    );
}

#[test]
fn difficulty_artifact_freezes_training_only_fit_and_checks_cached_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let corpus_path = dir.path().join("corpus");
    let corpus = import_fixture(&corpus_path).unwrap();
    let tokenizer = corpus
        .train_tokenizer(MIN_VOCAB_SIZE, PretokenizerProfile::LillmDefault)
        .unwrap();
    let train = build_shards(
        &dir.path().join("train"),
        &corpus,
        &tokenizer,
        Split::Train,
        BuildOptions::default(),
    )
    .unwrap();
    let held = build_shards(
        &dir.path().join("held"),
        &corpus,
        &tokenizer,
        Split::Validation,
        BuildOptions::default(),
    )
    .unwrap();
    let count = NonZeroU8::new(4).unwrap();
    let cache = dir.path().join("scores");
    let first = prepare_difficulty(&cache, &corpus, &train, count, &mut || Ok(())).unwrap();
    assert!(
        matches!(
            prepare_difficulty(&cache, &corpus, &held, count, &mut || Ok(())),
            Err(DifficultyError::TrainingSplit)
        ),
        "held-out fits cannot be requested"
    );
    for split in [Split::Validation, Split::Test] {
        let source = &corpus.manifest().splits[usize::from(split.code())];
        fs::remove_file(corpus_path.join("raw").join(&source.raw.path)).unwrap();
    }
    let independent = prepare_difficulty(
        &dir.path().join("other"),
        &corpus,
        &train,
        count,
        &mut || Ok(()),
    )
    .unwrap();
    let loaded = load_difficulty(&cache, &train, count).unwrap();
    assert_eq!(
        first.digest(),
        independent.digest(),
        "fit and scoring must not open either held-out split"
    );
    assert_eq!(
        first.digest(),
        loaded.digest(),
        "cache reads reproduce immutable score identity"
    );
    assert_eq!(
        first.metadata().bucket_counts.iter().sum::<u64>(),
        train.manifest().documents,
        "all eligible documents receive a score"
    );
    assert!(
        first
            .metadata()
            .bucket_counts
            .iter()
            .filter(|&&n| n > 0)
            .count()
            > 1,
        "fixture exposes multiple difficulty levels"
    );
    let (path, _) = cache_key(&cache, &train, count).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, bytes).unwrap();
    assert!(
        matches!(
            load_difficulty(&cache, &train, count),
            Err(DifficultyError::Invalid(_))
        ),
        "corrupted frozen scores must fail closed"
    );
}
