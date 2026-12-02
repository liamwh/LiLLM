//! A36 curriculum preview over HTTP: a published difficulty fit is read, bound
//! to its registered corpus and tokenizer, and never refitted or launched.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use jiff::Timestamp;
use lillm_data::curriculum::{load_difficulty, prepare_difficulty};
use lillm_data::dataset::{Split, import_fixture};
use lillm_data::shards::{BuildOptions, ShardSet, build_shards};
use lillm_data::tokenizer::{MIN_VOCAB_SIZE, PretokenizerProfile};
use lillm_registry::{DatasetRecord, Db, ResourceStatus, TokenizerRecord};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::ledger::Ledger;
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt;
use uuid::Uuid;

/// Bucket count every fitted fixture publishes.
const BUCKETS: u8 = 4;

struct Fixture {
    /// Throwaway LiLLM home backing the router.
    home: TempDir,
    app: Router,
    dataset: Uuid,
    tokenizer: Uuid,
    /// Published `datasets/<id>/shards/<tokenizer>` collection.
    collection: PathBuf,
    /// Registry handle for state changes after construction.
    db: Db,
}

fn buckets() -> std::num::NonZeroU8 {
    std::num::NonZeroU8::new(BUCKETS).unwrap()
}

fn cache_dir(collection: &Path) -> PathBuf {
    collection.join("difficulty").join(BUCKETS.to_string())
}

fn route(dataset: Uuid, tokenizer: Uuid, buckets: u8) -> String {
    format!("/api/v1/datasets/{dataset}/difficulty?tokenizer_id={tokenizer}&buckets={buckets}")
}

/// Sorted relative paths and bytes below `root`.
fn tree(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                out.push((
                    path.strip_prefix(root).unwrap().to_owned(),
                    std::fs::read(&path).unwrap(),
                ));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

fn only_file(dir: &Path) -> String {
    let mut names = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names.len(), 1, "exactly one cache file: {names:?}");
    names.pop().unwrap()
}

async fn get(app: &Router, path: &str) -> (StatusCode, Value) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri(path)
                .header("host", "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

/// Builds the worker's published layout for the committed fixture: corpus,
/// tokenizer, a three-document preparation and optionally its difficulty fit.
async fn prepared(fitted: bool) -> Fixture {
    let home = tempfile::tempdir().unwrap();
    // `registry.sqlite3` refuses writes until the one-way ledger cutover that
    // `lillm serve` requires; perform it on the throwaway home.
    Ledger::activate_project(home.path()).await.unwrap();
    let dataset = Uuid::now_v7();
    let tokenizer = Uuid::now_v7();
    let corpus = import_fixture(&home.path().join("datasets").join(dataset.to_string())).unwrap();
    let model = corpus
        .train_tokenizer(MIN_VOCAB_SIZE + 28, PretokenizerProfile::LillmDefault)
        .unwrap();
    let manifest = model
        .save(home.path().join("tokenizers").join(tokenizer.to_string()))
        .unwrap();
    let collection = home
        .path()
        .join("datasets")
        .join(dataset.to_string())
        .join("shards")
        .join(tokenizer.to_string());
    let mut splits = serde_json::Map::new();
    let mut sources = serde_json::Map::new();
    for split in Split::ALL {
        let entry = &corpus.manifest().splits[split as usize];
        let set = build_shards(
            &collection.join(split.name()),
            &corpus,
            &model,
            split,
            BuildOptions {
                max_documents: (split == Split::Train).then_some(3),
                max_document_tokens: Some(1024),
                ..BuildOptions::default()
            },
        )
        .unwrap();
        splits.insert(split.name().into(), json!(hex::encode(set.digest())));
        sources.insert(split.name().into(), json!(entry.documents_sha256));
    }
    let train = ShardSet::open(&collection.join("train")).unwrap();
    if fitted {
        prepare_difficulty(
            &cache_dir(&collection),
            &corpus,
            &train,
            buckets(),
            &mut || Ok(()),
        )
        .unwrap();
    }
    let prepared = json!({
        "format": "lillm.prepared-dataset.v1",
        "dataset_id": dataset,
        "tokenizer_id": tokenizer,
        "source_documents": sources,
        "tokenizer_json_sha256": hex::encode(model.digest().unwrap()),
        "seq_len": 16,
        "max_doc_tokens": 1024,
        "max_documents": 3,
        "splits": splits,
    });
    std::fs::write(
        collection.join("manifest.json"),
        serde_json::to_vec_pretty(&prepared).unwrap(),
    )
    .unwrap();
    let db = Db::open(&home.path().join("registry.sqlite3"))
        .await
        .unwrap();
    db.registry()
        .insert_dataset(&DatasetRecord {
            id: dataset,
            name: "fixture".into(),
            status: ResourceStatus::Ready,
            manifest_json: serde_json::to_value(corpus.manifest()).unwrap(),
            created_at: Timestamp::now(),
        })
        .await
        .unwrap();
    db.registry()
        .insert_tokenizer(&TokenizerRecord {
            id: tokenizer,
            name: "fixture".into(),
            dataset_id: Some(dataset),
            status: ResourceStatus::Ready,
            manifest_json: serde_json::to_value(&manifest).unwrap(),
            created_at: Timestamp::now(),
        })
        .await
        .unwrap();
    let app = router(ServerConfig::local(
        "127.0.0.1:8080".parse().unwrap(),
        home.path().to_owned(),
    ))
    .await
    .unwrap();
    Fixture {
        home,
        app,
        dataset,
        tokenizer,
        collection,
        db,
    }
}

#[tokio::test]
async fn previews_the_published_fit_with_its_eligible_exposure() {
    let f = prepared(true).await;
    let cache = cache_dir(&f.collection);
    let train = ShardSet::open(&f.collection.join("train")).unwrap();
    let expected = load_difficulty(&cache, &train, buckets()).unwrap();
    let published = tree(&cache);
    let (status, body) = get(&f.app, &route(f.dataset, f.tokenizer, BUCKETS)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "a fitted preparation previews: {body}"
    );
    assert_eq!(
        body["sha256"],
        json!(hex::encode(expected.digest())),
        "the recipe binds the verified fit digest"
    );
    assert_eq!(
        body["dataset_id"],
        json!(f.dataset.to_string()),
        "echoes the registered dataset"
    );
    assert_eq!(
        body["tokenizer_id"],
        json!(f.tokenizer.to_string()),
        "echoes the registered tokenizer"
    );
    assert_eq!(body["buckets"], BUCKETS, "echoes the bucket count");
    assert_eq!(body["split"], "train", "only the training split is fitted");
    assert_eq!(
        body["documents"], 3,
        "the fit covers exactly the eligible training prefix"
    );
    let counts = body["bucket_counts"].as_array().unwrap();
    assert_eq!(
        counts.len(),
        usize::from(BUCKETS),
        "every bucket is reported, including empty ones"
    );
    assert_eq!(
        counts.iter().map(|c| c.as_u64().unwrap()).sum::<u64>(),
        3,
        "no eligible document is dropped or repeated"
    );
    assert_eq!(
        body["minimum"].as_array().unwrap().len(),
        4,
        "four fitted feature minima in definition order"
    );
    assert_eq!(
        body["definition"],
        json!(expected.metadata().definition),
        "feature definitions come from the frozen fit"
    );
    let manifest = train.manifest();
    assert_eq!(
        body["shards_sha256"],
        json!(hex::encode(train.digest())),
        "exposes the training shard digest a recipe binds as its dataset"
    );
    assert_eq!(body["eligible_documents"], 3, "eligible documents");
    assert_eq!(
        body["eligible_raw_targets"],
        json!(manifest.tokens.get() - 2 * 3),
        "raw targets exclude the BOS and EOS of the three eligible documents"
    );
    assert_eq!(
        body["eligible_raw_bytes"],
        json!(manifest.text_bytes),
        "eligible bytes are the source text of the fitted prefix"
    );
    assert_eq!(
        tree(&cache),
        published,
        "the preview refits, rewrites and publishes nothing"
    );
    assert!(
        !f.collection.join("difficulty").join("3").exists(),
        "previewing another bucket count fits nothing"
    );
    let (status, body) = get(&f.app, &route(f.dataset, f.tokenizer, 3)).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::NOT_FOUND, Some("difficulty_unfitted")),
        "an unfitted bucket count is an explicit state: {body}"
    );
}

#[tokio::test]
async fn reports_missing_unready_malformed_and_unprepared_inputs_explicitly() {
    let f = prepared(true).await;
    let other = Uuid::now_v7();
    let (status, body) = get(&f.app, &route(other, f.tokenizer, BUCKETS)).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::NOT_FOUND, Some("not_found")),
        "unknown dataset: {body}"
    );
    let (status, body) = get(&f.app, &route(f.dataset, other, BUCKETS)).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::NOT_FOUND, Some("not_found")),
        "unknown tokenizer: {body}"
    );
    f.db.registry()
        .insert_tokenizer(&TokenizerRecord {
            id: other,
            name: "queued".into(),
            dataset_id: None,
            status: ResourceStatus::Queued,
            manifest_json: json!({}),
            created_at: Timestamp::now(),
        })
        .await
        .unwrap();
    let (status, body) = get(&f.app, &route(f.dataset, other, BUCKETS)).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::CONFLICT, Some("tokenizer_unavailable")),
        "tokenizer still being produced: {body}"
    );
    for (query, status, code) in [
        ("buckets=0", StatusCode::UNPROCESSABLE_ENTITY, "validation"),
        ("buckets=", StatusCode::BAD_REQUEST, "bad_request"),
        ("buckets=1&extra=1", StatusCode::BAD_REQUEST, "bad_request"),
    ] {
        let path = format!(
            "/api/v1/datasets/{}/difficulty?tokenizer_id={}&{query}",
            f.dataset, f.tokenizer
        );
        let (seen, body) = get(&f.app, &path).await;
        assert_eq!(
            (seen, body["code"].as_str()),
            (status, Some(code)),
            "{query}: {body}"
        );
    }
    let unfitted = prepared(false).await;
    let path = route(unfitted.dataset, unfitted.tokenizer, BUCKETS);
    let (status, body) = get(&unfitted.app, &path).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::NOT_FOUND, Some("difficulty_unfitted")),
        "prepared without difficulty buckets: {body}"
    );
    std::fs::remove_dir_all(&unfitted.collection).unwrap();
    let (status, body) = get(&unfitted.app, &path).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::NOT_FOUND, Some("dataset_unprepared")),
        "no preparation for this tokenizer: {body}"
    );
}

#[tokio::test]
async fn refuses_linked_tampered_and_unbound_fits() {
    let f = prepared(true).await;
    let path = route(f.dataset, f.tokenizer, BUCKETS);
    let cache = cache_dir(&f.collection);
    let fit = cache.join(only_file(&cache));
    let outside = f.home.path().join("outside.ldiff");
    std::fs::copy(&fit, &outside).unwrap();
    assert_eq!(get(&f.app, &path).await.0, StatusCode::OK);

    std::fs::remove_file(&fit).unwrap();
    std::os::unix::fs::symlink(&outside, &fit).unwrap();
    let (status, body) = get(&f.app, &path).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::NOT_FOUND, Some("difficulty_unfitted")),
        "a symlink never supplies scores, even to identical bytes: {body}"
    );
    std::fs::remove_file(&fit).unwrap();
    std::fs::copy(&outside, &fit).unwrap();

    let mut tampered = std::fs::read(&fit).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    std::fs::write(&fit, &tampered).unwrap();
    let (status, body) = get(&f.app, &path).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::CONFLICT, Some("difficulty_integrity")),
        "a tampered checksum fails closed: {body}"
    );
    std::fs::copy(&outside, &fit).unwrap();

    let train = f.collection.join("train").join("manifest.json");
    let original = std::fs::read(&train).unwrap();
    std::fs::copy(f.collection.join("valid").join("manifest.json"), &train).unwrap();
    let (status, body) = get(&f.app, &path).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::CONFLICT, Some("dataset_integrity")),
        "held-out shards cannot pose as the fitted training split: {body}"
    );
    std::fs::write(&train, &original).unwrap();
    assert_eq!(
        get(&f.app, &path).await.0,
        StatusCode::OK,
        "restoring the bound training manifest restores the preview"
    );

    let corpus = f
        .home
        .path()
        .join("datasets")
        .join(f.dataset.to_string())
        .join("manifest.json");
    let mut drifted: Value = serde_json::from_slice(&std::fs::read(&corpus).unwrap()).unwrap();
    drifted["preprocessing"] = json!("exact-text-v2");
    std::fs::write(&corpus, serde_json::to_vec_pretty(&drifted).unwrap()).unwrap();
    let (status, body) = get(&f.app, &path).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (StatusCode::CONFLICT, Some("dataset_integrity")),
        "the corpus must match its registry record: {body}"
    );
}
