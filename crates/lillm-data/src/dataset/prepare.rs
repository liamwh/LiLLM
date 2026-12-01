//! Freeze the test set before training and publish the corpus manifest last.

use std::{
    collections::{BinaryHeap, HashSet},
    fs::{self, File, OpenOptions},
    io,
    path::Path,
};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{
    CORPUS_FORMAT, Corpus, CorpusManifest, DatasetError, FileRecord, Holdout, PREPROCESSING,
    Provenance, RawFormat, ScanStats, Split, SplitManifest,
    clean::{RawContent, stream_raw},
    download::{
        DownloadPolicy, DownloadProgress, Permit, download_verified_with_permit,
        hash_file_with_permit, unrestricted, verify_file_with_permit,
    },
    fsutil::{sha256_hex, write_atomic},
    hub::HfHubFiles,
    index::{IndexReader, IndexRecord, IndexWriter},
    io_error, simple_name,
    source::{HF_ENDPOINT, TinyStoriesPinned, TinyStoriesVariant},
};

const FIXTURE_MANIFEST: &[u8] = include_bytes!("../../../../fixtures/corpus/manifest.json");
const FIXTURE_INPUTS: [&[u8]; 3] = [
    include_bytes!("../../../../fixtures/corpus/train.jsonl"),
    include_bytes!("../../../../fixtures/corpus/valid.jsonl"),
    include_bytes!("../../../../fixtures/corpus/test.jsonl"),
];

#[derive(Deserialize)]
struct FixtureManifest {
    format: String,
    licence: String,
    origin: String,
    files: [FixtureInput; 3],
    documents: u64,
}

#[derive(Deserialize)]
struct FixtureInput {
    #[serde(flatten)]
    file: FileRecord,
    documents: u64,
}

/// Installs the three committed Apache-2.0 splits and verifies their pins and counts.
/// `root` is the dataset directory itself.
pub fn import_fixture(root: &Path) -> Result<Corpus, DatasetError> {
    let input: FixtureManifest = serde_json::from_slice(FIXTURE_MANIFEST)?;
    if input.format != "lillm.fixture-corpus.v1"
        || input
            .files
            .iter()
            .try_fold(0u64, |sum, file| sum.checked_add(file.documents))
            != Some(input.documents)
    {
        return Err(DatasetError::UnexpectedFormat(
            "committed fixture manifest".into(),
        ));
    }
    let provenance = Provenance {
        source: "lillm-fixture-corpus-v1".into(),
        url: input.origin,
        revision: sha256_hex(FIXTURE_MANIFEST),
        licence: input.licence,
        licence_url: "https://www.apache.org/licenses/LICENSE-2.0".into(),
        retrieved_at: None,
    };
    let holdout = Holdout::Committed;
    let _lock = lock_root(root)?;
    if let Some(corpus) = reopen(root, &provenance, &holdout, &mut unrestricted)? {
        return Ok(corpus);
    }

    for ((split, input), content) in Split::ALL.into_iter().zip(&input.files).zip(FIXTURE_INPUTS) {
        let file = &input.file;
        if file.path != format!("{}.jsonl", split.name())
            || file.bytes != content.len() as u64
            || file.sha256 != sha256_hex(content)
        {
            return Err(DatasetError::UnexpectedFormat(format!(
                "committed fixture pin for {}",
                file.path
            )));
        }
        let path = root.join("raw").join(&file.path);
        write_atomic(&path, content).map_err(io_error(&path))?;
    }
    let [train, valid, test] = &input.files;
    let format = RawFormat::Jsonl;
    let mut train_writer = PreparedSplit::new(root, Split::Train, &train.file, format)?;
    let mut valid_writer = PreparedSplit::new(root, Split::Validation, &valid.file, format)?;
    let mut test_writer = PreparedSplit::new(root, Split::Test, &test.file, format)?;
    let mut heldout = HashSet::new();
    scan_into(
        root,
        &mut test_writer,
        &mut heldout,
        true,
        &mut unrestricted,
    )?;
    scan_into(
        root,
        &mut valid_writer,
        &mut heldout,
        true,
        &mut unrestricted,
    )?;
    scan_into(
        root,
        &mut train_writer,
        &mut heldout,
        false,
        &mut unrestricted,
    )?;
    let splits = [
        train_writer.finish(root, &mut unrestricted)?,
        valid_writer.finish(root, &mut unrestricted)?,
        test_writer.finish(root, &mut unrestricted)?,
    ];
    if splits
        .iter()
        .zip(&input.files)
        .any(|(actual, pin)| actual.documents != pin.documents)
    {
        return Err(DatasetError::UnexpectedFormat(
            "committed fixture counts changed during validation".into(),
        ));
    }
    publish(root, provenance.source.clone(), provenance, holdout, splits)
}

/// Downloads one immutable TinyStories release and freezes final test documents.
/// Run on a blocking worker, not an asynchronous executor thread.
pub fn import_tinystories(
    root: &Path,
    variant: TinyStoriesVariant,
    seed: u64,
    test_documents: u64,
    policy: &DownloadPolicy,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<Corpus, DatasetError> {
    import_tinystories_with_permit(
        root,
        variant,
        seed,
        test_documents,
        policy,
        progress,
        &mut unrestricted,
    )
}

/// Imports a pinned TinyStories-compatible source, allowing a test Hub endpoint.
/// `test_documents` must leave at least one usable validation document.
pub fn import_tinystories_pinned(
    root: &Path,
    pinned: &TinyStoriesPinned,
    endpoint: &str,
    seed: u64,
    test_documents: u64,
    policy: &DownloadPolicy,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<Corpus, DatasetError> {
    import_pinned_with_permit(
        root,
        pinned,
        endpoint,
        (seed, test_documents),
        policy,
        progress,
        &mut unrestricted,
    )
}

/// Imports the production pin in a private, resumable working directory.
///
/// Run on a blocking worker. `permit` gates bounded CPU, filesystem and
/// network work, including in-flight requests and retry delays. An error stops
/// acquisition before it publishes a corpus manifest; raw prefixes remain resumable.
pub fn import_tinystories_with_permit(
    root: &Path,
    variant: TinyStoriesVariant,
    seed: u64,
    test_documents: u64,
    policy: &DownloadPolicy,
    progress: &mut dyn FnMut(DownloadProgress),
    permit: &mut dyn FnMut() -> Result<(), DatasetError>,
) -> Result<Corpus, DatasetError> {
    import_pinned_with_permit(
        root,
        &TinyStoriesPinned::production(variant),
        HF_ENDPOINT,
        (seed, test_documents),
        policy,
        progress,
        permit,
    )
}

/// Checks a complete published corpus against the production pin and frozen
/// holdout, including raw bytes and index digests. Never writes or uses the Hub.
pub fn verify_tinystories_with_permit(
    root: &Path,
    variant: TinyStoriesVariant,
    seed: u64,
    test_documents: u64,
    permit: &mut dyn FnMut() -> Result<(), DatasetError>,
) -> Result<Corpus, DatasetError> {
    permit()?;
    let corpus = Corpus::open(root)?;
    let pinned = TinyStoriesPinned::production(variant);
    check_pinned(
        &corpus,
        &pinned,
        &pinned_provenance(&pinned),
        &Holdout::Ranked {
            seed,
            test_documents,
        },
    )?;
    verify_corpus_files(root, &corpus, permit)?;
    Ok(corpus)
}

pub(super) fn import_pinned_with_permit(
    root: &Path,
    pinned: &TinyStoriesPinned,
    endpoint: &str,
    selection: (u64, u64),
    policy: &DownloadPolicy,
    progress: &mut dyn FnMut(DownloadProgress),
    permit: &mut Permit<'_>,
) -> Result<Corpus, DatasetError> {
    permit()?;
    let (seed, test_documents) = selection;
    let Some((owner, name)) = pinned.repo_id.split_once('/') else {
        return Err(DatasetError::InvalidArgument(
            "Hub repository must be owner/name".into(),
        ));
    };
    let [(train_split, train), (heldout_split, heldout_file)] = &pinned.files;
    if ![
        owner,
        name,
        &pinned.dataset_id,
        &train.path,
        &heldout_file.path,
    ]
    .iter()
    .all(|n| simple_name(n))
        || train.path == heldout_file.path
        || *train_split != Split::Train
        || *heldout_split != Split::Validation
        || test_documents == 0
        || !super::hub::is_commit(&pinned.revision)
    {
        return Err(DatasetError::InvalidArgument(
            "invalid pinned TinyStories source or empty test quota".into(),
        ));
    }
    let mut provenance = pinned_provenance(pinned);
    let holdout = Holdout::Ranked {
        seed,
        test_documents,
    };
    let _lock = lock_root(root)?;
    if let Some(corpus) = open_if_prepared(root)? {
        check_pinned(&corpus, pinned, &provenance, &holdout)?;
        verify_corpus_files(root, &corpus, permit)?;
        return Ok(corpus);
    }
    discard_interrupted_temps(root, permit)?;
    let hub = HfHubFiles::new(Some(endpoint), owner, name, &pinned.revision, root)?;
    for record in [train, heldout_file] {
        download_verified_with_permit(
            &hub,
            record,
            &root.join("raw").join(&record.path),
            policy,
            progress,
            permit,
        )?;
    }
    provenance.retrieved_at = Some(jiff::Timestamp::now());
    permit()?;
    let format = RawFormat::EndoftextDelimited;
    let mut train_writer = PreparedSplit::new(root, Split::Train, train, format)?;
    let mut valid_writer = PreparedSplit::new(root, Split::Validation, heldout_file, format)?;
    let mut test_writer = PreparedSplit::new(root, Split::Test, heldout_file, format)?;
    let mut heldout = HashSet::new();
    let mut candidates = Vec::new();
    scan(
        root,
        heldout_file,
        format,
        SplitHashes::Holdout(&mut heldout),
        &mut valid_writer.manifest.excluded,
        permit,
        |doc| {
            candidates.push(doc);
            Ok(())
        },
    )?;
    let take = usize::try_from(test_documents)
        .ok()
        .filter(|n| *n < candidates.len())
        .ok_or_else(|| {
            DatasetError::InvalidArgument(
                "final test size must leave at least one distinct validation document".into(),
            )
        })?;
    // Keep only the lowest ranks, then write both splits in upstream order.
    // Ordinal breaks ties exactly as in the v1 selection rule.
    let mut ranks = BinaryHeap::with_capacity(take);
    for (ordinal, doc) in candidates.iter().enumerate() {
        permit()?;
        let mut h = Sha256::new();
        h.update(b"lillm-holdout-rank-v1");
        h.update(seed.to_le_bytes());
        h.update(doc.hash);
        let rank = (<[u8; 32]>::from(h.finalize()), ordinal);
        if ranks.len() < take {
            ranks.push(rank);
        } else if let Some(mut worst) = ranks.peek_mut()
            && rank < *worst
        {
            *worst = rank;
        }
    }
    let mut selected = HashSet::with_capacity(take);
    for (_, ordinal) in ranks {
        permit()?;
        selected.insert(ordinal);
    }
    for (ordinal, doc) in candidates.into_iter().enumerate() {
        permit()?;
        let writer = if selected.contains(&ordinal) {
            &mut test_writer
        } else {
            &mut valid_writer
        };
        writer.add(&doc)?;
    }
    scan_into(root, &mut train_writer, &mut heldout, false, permit)?;
    let splits = [
        train_writer.finish(root, permit)?,
        valid_writer.finish(root, permit)?,
        test_writer.finish(root, permit)?,
    ];
    permit()?;
    publish(root, pinned.dataset_id.clone(), provenance, holdout, splits)
}

// Only an incomplete, locked working directory reaches this path. Remove
// temporary files left by the kernel killing a previous importer, not raw
// prefixes or completed indexes.
fn discard_interrupted_temps(root: &Path, permit: &mut Permit<'_>) -> Result<(), DatasetError> {
    let entries = fs::read_dir(root).map_err(io_error(root))?;
    for entry in entries {
        permit()?;
        let entry = entry.map_err(io_error(root))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some((stem, suffix)) = name.split_once(".tmp-") else {
            continue;
        };
        if matches!(
            stem,
            "train.ldx" | "valid.ldx" | "test.ldx" | "manifest.json"
        ) && suffix
            .split_once('-')
            .is_some_and(|(pid, id)| pid.parse::<u32>().is_ok() && id.parse::<u64>().is_ok())
        {
            let path = entry.path();
            fs::remove_file(&path).map_err(io_error(&path))?;
        }
    }
    Ok(())
}

fn pinned_provenance(pinned: &TinyStoriesPinned) -> Provenance {
    Provenance {
        source: pinned.repo_id.clone(),
        url: pinned.url.clone(),
        revision: pinned.revision.clone(),
        licence: pinned.licence.clone(),
        licence_url: pinned.licence_url.clone(),
        retrieved_at: None,
    }
}

fn check_pinned(
    corpus: &Corpus,
    pinned: &TinyStoriesPinned,
    provenance: &Provenance,
    holdout: &Holdout,
) -> Result<(), DatasetError> {
    let manifest = corpus.manifest();
    let mut existing = manifest.provenance.clone();
    existing.retrieved_at = None;
    let [train, valid, test] = &manifest.splits;
    if manifest.dataset_id != pinned.dataset_id
        || existing != *provenance
        || manifest.provenance.retrieved_at.is_none()
        || manifest.holdout != *holdout
        || !matches!(holdout, Holdout::Ranked { test_documents, .. } if *test_documents == test.documents)
        || train.raw != pinned.files[0].1
        || valid.raw != pinned.files[1].1
        || test.raw != valid.raw
        || manifest
            .splits
            .iter()
            .any(|split| split.raw_format != RawFormat::EndoftextDelimited)
    {
        return Err(DatasetError::InvalidArgument(
            "prepared corpus uses a different source pin or frozen holdout".into(),
        ));
    }
    Ok(())
}

fn lock_root(root: &Path) -> Result<File, DatasetError> {
    let raw = root.join("raw");
    fs::create_dir_all(&raw).map_err(io_error(&raw))?;
    let path = root.join(".prepare.lock");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(io_error(&path))?;
    file.try_lock()
        .map_err(|error| io_error(&path)(error.into()))?;
    Ok(file)
}

fn reopen(
    root: &Path,
    provenance: &Provenance,
    holdout: &Holdout,
    permit: &mut Permit<'_>,
) -> Result<Option<Corpus>, DatasetError> {
    let Some(corpus) = open_if_prepared(root)? else {
        return Ok(None);
    };
    if corpus.manifest().provenance != *provenance || corpus.manifest().holdout != *holdout {
        return Err(DatasetError::InvalidArgument(
            "cannot change the source or frozen holdout of a prepared corpus".into(),
        ));
    }
    verify_corpus_files(root, &corpus, permit)?;
    Ok(Some(corpus))
}

fn open_if_prepared(root: &Path) -> Result<Option<Corpus>, DatasetError> {
    match Corpus::open(root) {
        Ok(corpus) => Ok(Some(corpus)),
        Err(DatasetError::Io { source, .. }) if source.kind() == io::ErrorKind::NotFound => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn verify_corpus_files(
    root: &Path,
    corpus: &Corpus,
    permit: &mut Permit<'_>,
) -> Result<(), DatasetError> {
    let mut checked = HashSet::new();
    for split in &corpus.manifest().splits {
        if checked.insert(&split.raw.path) {
            verify_file_with_permit(&root.join("raw").join(&split.raw.path), &split.raw, permit)?;
        }
        let path = root.join(&split.index.path);
        let index = IndexReader::open_with_permit(&path, &split.index, permit)?;
        let header = index.header();
        if header.split != split.split
            || header.raw_format != split.raw_format
            || header.document_count != split.documents
            || hex::encode(header.documents_digest) != split.documents_sha256
        {
            return Err(DatasetError::UnexpectedFormat(format!(
                "index header disagrees with manifest: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn publish(
    root: &Path,
    dataset_id: String,
    provenance: Provenance,
    holdout: Holdout,
    splits: [SplitManifest; 3],
) -> Result<Corpus, DatasetError> {
    let manifest = CorpusManifest {
        format: CORPUS_FORMAT.into(),
        dataset_id,
        provenance,
        preprocessing: PREPROCESSING.into(),
        holdout,
        splits,
    };
    let path = root.join("manifest.json");
    write_atomic(&path, &serde_json::to_vec_pretty(&manifest)?).map_err(io_error(&path))?;
    Corpus::open(root)
}

struct Candidate {
    offset: u64,
    length: u32,
    text_bytes: usize,
    id: String,
    hash: [u8; 32],
}

struct PreparedSplit {
    writer: IndexWriter,
    manifest: SplitManifest,
}

impl PreparedSplit {
    fn new(
        root: &Path,
        split: Split,
        raw: &FileRecord,
        raw_format: RawFormat,
    ) -> Result<Self, DatasetError> {
        let index = FileRecord {
            path: format!("{}.ldx", split.name()),
            bytes: 0,
            sha256: String::new(),
        };
        let writer = IndexWriter::create(&root.join(&index.path), raw_format, split)?;
        Ok(Self {
            writer,
            manifest: SplitManifest {
                split,
                raw: raw.clone(),
                raw_format,
                index,
                documents: 0,
                documents_sha256: String::new(),
                text_bytes: 0,
                text_length_bins: [0; 11],
                excluded: ScanStats::default(),
            },
        })
    }

    fn add(&mut self, doc: &Candidate) -> Result<(), DatasetError> {
        let bin = doc
            .text_bytes
            .saturating_sub(1)
            .checked_ilog2()
            .unwrap_or(0)
            .saturating_sub(3)
            .min(10);
        self.manifest.text_length_bins[bin as usize] += 1;
        self.manifest.text_bytes += doc.text_bytes as u64;
        self.writer.push(IndexRecord {
            offset: doc.offset,
            length: doc.length,
            id: &doc.id,
            hash: doc.hash,
        })
    }

    fn finish(
        mut self,
        root: &Path,
        permit: &mut Permit<'_>,
    ) -> Result<SplitManifest, DatasetError> {
        let summary = self.writer.finish(permit)?;
        if summary.document_count == 0 {
            return Err(DatasetError::UnexpectedFormat(format!(
                "{} split has no usable documents",
                self.manifest.split.name()
            )));
        }
        let path = root.join(&self.manifest.index.path);
        self.manifest.index.bytes = fs::metadata(&path).map_err(io_error(&path))?.len();
        self.manifest.index.sha256 = hash_file_with_permit(&path, permit)?;
        self.manifest.documents = summary.document_count;
        self.manifest.documents_sha256 = hex::encode(summary.documents_digest);
        if self.manifest.excluded != ScanStats::default() {
            tracing::warn!(split = self.manifest.split.name(), excluded = ?self.manifest.excluded, "excluded raw documents");
        }
        Ok(self.manifest)
    }
}

fn scan_into(
    root: &Path,
    output: &mut PreparedSplit,
    heldout: &mut HashSet<[u8; 32]>,
    hold: bool,
    permit: &mut Permit<'_>,
) -> Result<(), DatasetError> {
    let mut exclusions = ScanStats::default();
    scan(
        root,
        &output.manifest.raw.clone(),
        output.manifest.raw_format,
        if hold {
            SplitHashes::Holdout(heldout)
        } else {
            SplitHashes::Train(heldout)
        },
        &mut exclusions,
        permit,
        |candidate| output.add(&candidate),
    )?;
    output.manifest.excluded = exclusions;
    Ok(())
}

enum SplitHashes<'a> {
    Holdout(&'a mut HashSet<[u8; 32]>),
    Train(&'a HashSet<[u8; 32]>),
}

fn scan(
    root: &Path,
    raw: &FileRecord,
    format: RawFormat,
    mut split_hashes: SplitHashes<'_>,
    exclusions: &mut ScanStats,
    permit: &mut Permit<'_>,
    mut accept: impl FnMut(Candidate) -> Result<(), DatasetError>,
) -> Result<(), DatasetError> {
    let path = root.join("raw").join(&raw.path);
    let mut saw_separator = false;
    let mut seen = HashSet::new();
    let mut ids = HashSet::new();
    for slot in stream_raw(&path, format, permit)? {
        let slot = slot?;
        saw_separator |= slot.terminated;
        let (id, text) = match slot.content {
            RawContent::Malformed { utf8 } => {
                if utf8 {
                    exclusions.invalid_utf8 += 1;
                } else {
                    exclusions.malformed += 1;
                }
                continue;
            }
            RawContent::Json(row) => {
                if !simple_name(&row.id) || !ids.insert(row.id.clone()) {
                    exclusions.malformed += 1;
                    continue;
                }
                (row.id, row.text)
            }
            RawContent::Text(text) => (format!("{}:{:08}", raw.path, slot.ordinal), text),
        };
        if text.trim().is_empty() {
            exclusions.empty += 1;
            continue;
        }
        let hash: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        if !seen.insert(hash) {
            exclusions.duplicates += 1;
            continue;
        }
        let leaked = match &mut split_hashes {
            SplitHashes::Holdout(heldout) => !heldout.insert(hash),
            SplitHashes::Train(heldout) => heldout.contains(&hash),
        };
        if leaked {
            exclusions.leakage += 1;
            continue;
        }
        accept(Candidate {
            offset: slot.start,
            length: slot.len,
            text_bytes: text.len(),
            id,
            hash,
        })?;
    }
    if format == RawFormat::EndoftextDelimited && !saw_separator {
        return Err(DatasetError::UnexpectedFormat(format!(
            "{} has no TinyStories record separator",
            path.display()
        )));
    }
    Ok(())
}
