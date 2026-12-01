#![allow(clippy::unwrap_used)]

use std::{
    collections::BTreeSet,
    io::{Seek, SeekFrom},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

use super::*;
use crate::dataset::{
    download::{DownloadPolicy, download_verified, part_path},
    hub::{HfHubFiles, HubFiles},
    source::TinyStoriesPinned,
};

const COMMIT: &str = "0987654321098765432109876543210987654321";
const TRAIN: &[u8] = b"Train A.\n<|endoftext|>\nHold B.\n<|endoftext|>\nTrain A.\n<|endoftext|>\n\xff\n<|endoftext|>\n\n<|endoftext|>\nTrain C.";
const HELDOUT: &[u8] =
    b"Hold A.\n<|endoftext|>\nHold B.\n<|endoftext|>\nHold A.\n<|endoftext|>\nHold C.";

fn pin(path: &str, bytes: &[u8]) -> FileRecord {
    FileRecord {
        path: path.into(),
        bytes: bytes.len() as u64,
        sha256: fsutil::sha256_hex(bytes),
    }
}

fn policy() -> DownloadPolicy {
    DownloadPolicy {
        chunk_bytes: 19,
        max_retries: 1,
        max_file_bytes: 512,
        retry_backoff: Duration::ZERO,
    }
}

async fn mock_file(
    server: &MockServer,
    pin: &FileRecord,
    bytes: &'static [u8],
    retries: Arc<AtomicUsize>,
) -> String {
    let resolve = format!("/datasets/local/stories/resolve/{COMMIT}/{}", pin.path);
    Mock::given(method("POST"))
        .and(path(format!(
            "/api/datasets/local/stories/paths-info/{COMMIT}"
        )))
        .and(body_json(serde_json::json!({"paths":[pin.path]})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!([{
                "type":"file", "oid":"test", "path":pin.path, "size":pin.bytes,
                "lfs":{"size":pin.bytes, "sha256":pin.sha256}
            }])),
        )
        .expect(1)
        .mount(server)
        .await;
    Mock::given(method("HEAD"))
        .and(path(resolve.clone()))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-repo-commit", COMMIT)
                .insert_header("x-linked-size", pin.bytes.to_string())
                .insert_header("etag", pin.sha256.as_str()),
        )
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path(resolve.clone()))
        .respond_with(move |request: &Request| {
            let range = request
                .headers
                .get("range")
                .unwrap()
                .to_str()
                .unwrap()
                .strip_prefix("bytes=")
                .unwrap();
            let (start, end) = range.split_once('-').unwrap();
            let start: usize = start.parse().unwrap();
            let end: usize = end.parse().unwrap();
            assert!(
                end < bytes.len() && end >= start && end - start < 19,
                "client must request a bounded inclusive byte range"
            );
            if start == 2 && retries.fetch_add(1, Ordering::Relaxed) == 0 {
                return ResponseTemplate::new(503);
            }
            ResponseTemplate::new(206)
                .insert_header(
                    "content-range",
                    format!("bytes {start}-{end}/{}", bytes.len()),
                )
                .set_body_bytes(bytes[start..=end].to_vec())
        })
        .mount(server)
        .await;
    resolve
}

#[tokio::test]
async fn pinned_range_import_resumes_and_freezes_disjoint_exact_splits() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let train = pin("training.txt", TRAIN);
    let valid = pin("heldout.txt", HELDOUT);
    let retries = Arc::new(AtomicUsize::new(0));
    mock_file(&server, &train, TRAIN, Arc::clone(&retries)).await;
    mock_file(&server, &valid, HELDOUT, Arc::clone(&retries)).await;
    std::fs::create_dir(root.join("raw")).unwrap();
    std::fs::write(part_path(&root.join("raw").join(&train.path)), &TRAIN[..2]).unwrap();
    let pins = TinyStoriesPinned {
        dataset_id: "range-fixture".into(),
        repo_id: "local/stories".into(),
        revision: COMMIT.into(),
        url: "original stories used for HTTP tests".into(),
        licence: "Apache-2.0".into(),
        licence_url: "LICENSE".into(),
        files: [(Split::Train, train), (Split::Validation, valid)],
    };
    let endpoint = server.uri();
    tokio::task::spawn_blocking(move || {
        let mut progress = Vec::new();
        let corpus =
            import_tinystories_pinned(&root, &pins, &endpoint, 17, 1, &policy(), &mut |p| {
                progress.push(p)
            })
            .unwrap();
        assert_eq!(
            progress[0].bytes_done, 2,
            "resume starts at the durable partial prefix"
        );
        let read = |split| {
            corpus
                .documents(split)
                .unwrap()
                .map(|doc| doc.unwrap().text)
                .collect::<BTreeSet<_>>()
        };
        let train = read(Split::Train);
        let valid = read(Split::Validation);
        let test = read(Split::Test);
        assert_eq!(
            train,
            ["Train A.".to_owned(), "Train C.".to_owned()].into(),
            "held-out text, duplicate, malformed and empty slots must not train"
        );
        assert_eq!(
            test.len(),
            1,
            "the frozen outcome has the requested exact quota"
        );
        assert!(
            test.is_disjoint(&valid),
            "validation and final test must be disjoint"
        );
        assert_eq!(
            test.union(&valid).cloned().collect::<BTreeSet<_>>(),
            [
                "Hold A.".to_owned(),
                "Hold B.".to_owned(),
                "Hold C.".to_owned()
            ]
            .into(),
            "held-out candidates are partitioned after deduplication"
        );
        let stats = &corpus.manifest().splits[0].excluded;
        assert_eq!(
            (
                stats.duplicates,
                stats.leakage,
                stats.empty,
                stats.invalid_utf8
            ),
            (1, 1, 1, 1),
            "exclusion classes must remain distinguishable"
        );
        let index = corpus.manifest().splits[2].documents_sha256.clone();
        let reopened =
            import_tinystories_pinned(&root, &pins, &endpoint, 17, 1, &policy(), &mut |_| {})
                .unwrap();
        assert_eq!(
            reopened.manifest().splits[2].documents_sha256,
            index,
            "retry keeps the original test membership"
        );
        assert!(
            import_tinystories_pinned(&root, &pins, &endpoint, 18, 1, &policy(), &mut |_| {})
                .is_err(),
            "cannot reset held-out selection after publication"
        );
    })
    .await
    .unwrap();
    assert_eq!(
        retries.load(Ordering::Relaxed),
        2,
        "HTTP 503 is retried once without consuming data"
    );
}

#[tokio::test]
async fn rejected_ranges_and_bad_content_never_publish() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let pin = pin("small.txt", b"pinned");
    let resolve = format!("/datasets/local/stories/resolve/{COMMIT}/{}", pin.path);
    Mock::given(method("POST"))
        .and(path(format!(
            "/api/datasets/local/stories/paths-info/{COMMIT}"
        )))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!([{
                "type":"file", "oid":"test", "path":pin.path, "size":pin.bytes
            }])),
        )
        .mount(&server)
        .await;
    Mock::given(method("HEAD"))
        .and(path(resolve.clone()))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-repo-commit", COMMIT)
                .insert_header("x-linked-size", "6")
                .insert_header("etag", "test"),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(resolve.clone()))
        .and(header("range", "bytes=1-2"))
        .respond_with(
            ResponseTemplate::new(200).set_body_bytes(b"incorrect full response".to_vec()),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(resolve))
        .and(header("range", "bytes=0-5"))
        .respond_with(ResponseTemplate::new(206).set_body_bytes(b"wrongs".to_vec()))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = server.uri();
    tokio::task::spawn_blocking(move || {
        let client = HfHubFiles::new(Some(&endpoint), "local", "stories", COMMIT, &root).unwrap();
        assert!(
            client.get_range(&pin.path, 1, 3).is_err(),
            "the client must reject a server ignoring Range"
        );
        let dest = root.join("result");
        assert!(
            matches!(
                download_verified(&client, &pin, &dest, &policy(), &mut |_| {}),
                Err(DatasetError::ChecksumMismatch { .. })
            ),
            "the body must match its pinned digest"
        );
        assert!(
            !dest.exists(),
            "unverified bytes never become the published raw file"
        );
        assert!(
            !part_path(&dest).exists(),
            "a fully downloaded corrupt prefix must not poison all resumes"
        );
    })
    .await
    .unwrap();
}

#[test]
fn samples_use_pinned_descriptors_without_advancing_their_cursor() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let corpus = import_fixture(root).unwrap();
    assert_eq!(
        corpus
            .manifest()
            .splits
            .each_ref()
            .map(|split| split.documents),
        [44, 10, 10],
        "verify committed split counts"
    );
    let split = &corpus.manifest().splits[2];
    let mut raw = File::open(root.join("raw").join(&split.raw.path)).unwrap();
    let mut index = File::open(root.join(&split.index.path)).unwrap();
    raw.seek(SeekFrom::Start(15)).unwrap();
    index.seek(SeekFrom::Start(20)).unwrap();
    let samples = sample_split(&raw, &index, split, 3).unwrap();
    let expected = corpus
        .documents(Split::Test)
        .unwrap()
        .take(3)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        samples, expected,
        "descriptors are read at verified offsets"
    );
    assert_eq!(
        raw.stream_position().unwrap(),
        15,
        "do not touch shared raw offsets"
    );
    assert_eq!(
        index.stream_position().unwrap(),
        20,
        "do not touch shared index offsets"
    );
    assert!(
        sample_split(&raw, &index, &corpus.manifest().splits[1], 3).is_err(),
        "an index descriptor from the wrong split must not be trusted"
    );
}
