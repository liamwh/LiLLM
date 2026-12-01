use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lillm_data::dataset::{
    Corpus, DatasetError, Holdout, Split,
    download::{
        DownloadPolicy, DownloadProgress, import_tinystories_with_permit, verify_file,
        verify_tinystories_with_permit,
    },
    import_fixture,
    source::TinyStoriesVariant,
};
use lillm_data::tokenizer::{
    BpeTokenizer, PretokenizerProfile, TOKENIZER_JSON_FILE, TokenizerManifest,
};
use lillm_registry::specs::{DatasetSource, JobSpec, PretokenizerProfileName};
use lillm_registry::{DatasetRecord, ResourceStatus, TokenizerRecord};
use lillm_train::worker::ChildContext;

use super::{
    Gate, JobResult, MANIFEST, Scratch, blocking, check_running, ensure_dir, invalid,
    open_registry, present, publish_dir, require_dir, require_file, sync_dir,
};

const FIXTURE_BYTES: u64 = (include_bytes!("../../../../fixtures/corpus/train.jsonl").len()
    + include_bytes!("../../../../fixtures/corpus/valid.jsonl").len()
    + include_bytes!("../../../../fixtures/corpus/test.jsonl").len())
    as u64;
const FIXTURE_ID: &str = "lillm-fixture-corpus-v1";

const TINYSTORIES_VARIANT: TinyStoriesVariant = TinyStoriesVariant::V1;
const TINYSTORIES_TEST_SEED: u64 = 0;
const TINYSTORIES_TEST_DOCUMENTS: u64 = 1_000;

enum CorpusStage {
    Fixture(Scratch),
    TinyStories(PathBuf),
}

impl CorpusStage {
    fn path(&self) -> &Path {
        match self {
            Self::Fixture(scratch) => scratch.path(),
            Self::TinyStories(path) => path,
        }
    }
}

fn validate_download_cap(source: DatasetSource, max_bytes: Option<u64>) -> JobResult {
    let (name, required) = match source {
        DatasetSource::Fixture => ("fixture", FIXTURE_BYTES),
        DatasetSource::TinyStories => ("pinned TinyStories", TINYSTORIES_VARIANT.raw_bytes()),
    };
    if let Some(cap) = max_bytes
        && cap < required
    {
        return Err(invalid(format!(
            "{name} requires {required} raw bytes, exceeding max_bytes {cap}"
        ))
        .into());
    }
    Ok(())
}

pub(crate) fn load_registered_corpus(home: &Path, record: &DatasetRecord) -> JobResult<Corpus> {
    if record.status != ResourceStatus::Ready {
        return Err(invalid(format!("dataset {} is not ready", record.id)).into());
    }
    let parent = home.join("datasets");
    require_dir(&parent)?;
    let corpus = open_corpus(&parent.join(record.id.to_string()))?;
    if serde_json::to_value(corpus.manifest())? != record.manifest_json {
        return Err(invalid(format!(
            "dataset {} manifest disagrees with its registry record",
            record.id
        ))
        .into());
    }
    Ok(corpus)
}

fn open_corpus(root: &Path) -> JobResult<Corpus> {
    require_dir(root)?;
    require_file(&root.join(MANIFEST))?;
    let corpus = Corpus::open(root)?;
    let raw = root.join("raw");
    require_dir(&raw)?;
    for split in &corpus.manifest().splits {
        require_file(&root.join(&split.index.path))?;
        require_file(&raw.join(&split.raw.path))?;
    }
    Ok(corpus)
}

pub(crate) fn load_registered_tokenizer(
    home: &Path,
    record: &TokenizerRecord,
) -> JobResult<BpeTokenizer> {
    if record.status != ResourceStatus::Ready {
        return Err(invalid(format!("tokenizer {} is not ready", record.id)).into());
    }
    let parent = home.join("tokenizers");
    require_dir(&parent)?;
    let root = parent.join(record.id.to_string());
    let manifest = read_tokenizer_manifest(&root)?;
    if serde_json::to_value(&manifest)? != record.manifest_json {
        return Err(invalid(format!(
            "tokenizer {} manifest disagrees with its registry record",
            record.id
        ))
        .into());
    }
    Ok(BpeTokenizer::load(root)?)
}

fn read_tokenizer_manifest(root: &Path) -> JobResult<TokenizerManifest> {
    require_dir(root)?;
    let path = root.join(MANIFEST);
    require_file(&path)?;
    require_file(&root.join(TOKENIZER_JSON_FILE))?;
    let manifest: TokenizerManifest = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    if manifest.tokenizer_json_file != TOKENIZER_JSON_FILE {
        return Err(invalid("tokenizer manifest does not name tokenizer.json").into());
    }
    Ok(manifest)
}

#[tracing::instrument(skip_all, fields(job_id = %context.job_id()), err)]
pub(crate) async fn download_dataset(context: ChildContext) -> JobResult {
    let JobSpec::DownloadDataset { source, max_bytes } = context.envelope().spec else {
        return Err(invalid("download_dataset received a different job kind").into());
    };
    validate_download_cap(source, max_bytes)?;
    let db = open_registry(&context).await?;
    let registry = db.registry();
    let id = context.job_id();
    let created_at = context
        .claim()
        .record
        .created_at
        .ok_or_else(|| invalid("job lacks its registration time"))?;
    let registered = registry.get_dataset(id).await?;
    let (context, publication) = blocking(context, move |context| {
        check_running(context)?;
        let parent = context.home().join("datasets");
        ensure_dir(&parent)?;
        let target = parent.join(id.to_string());
        let existing = present(&target)?;
        if !existing && registered.is_some() {
            return Err(invalid("registered dataset directory is missing").into());
        }
        let (name, corpus, staged) = match source {
            DatasetSource::Fixture => {
                let (corpus, stage) = stage_fixture(context, &parent, &target, existing)?;
                ("LiLLM fixture", corpus, stage)
            }
            DatasetSource::TinyStories => {
                let (corpus, stage) = stage_tinystories(context, &parent, &target, existing)?;
                ("TinyStories", corpus, stage)
            }
        };
        let manifest_json = serde_json::to_value(corpus.manifest())?;
        if let Some(record) = registered {
            if record.status != ResourceStatus::Ready || record.manifest_json != manifest_json {
                return Err(invalid("published dataset disagrees with its registry record").into());
            }
            return Ok(None);
        }
        let record = DatasetRecord {
            id,
            name: name.into(),
            status: ResourceStatus::Ready,
            manifest_json,
            created_at,
        };
        Ok(Some((target, staged, record)))
    })
    .await?;

    if let Some((target, staged, record)) = publication {
        let registry = registry.for_attempt(context.claim());
        registry
            .publish_for_attempt(&target, || {
                check_running(&context)?;
                match &staged {
                    Some(stage) => publish_dir(stage.path(), &target),
                    None => sync_dir(
                        target
                            .parent()
                            .ok_or_else(|| invalid("dataset has no parent"))?,
                    ),
                }
            })
            .await?;
        check_running(&context)?;
        registry.insert_dataset(&record).await?;
    }
    Ok(())
}

fn stage_fixture(
    context: &ChildContext,
    parent: &Path,
    target: &Path,
    existing: bool,
) -> JobResult<(Corpus, Option<CorpusStage>)> {
    // The entire committed fixture is less than 25 KiB and fits one permit.
    let scratch = Scratch::new(parent, context.attempt_id())?;
    let expected = import_fixture(scratch.path())?;
    if !existing {
        sync_dir(scratch.path())?;
        return Ok((expected, Some(CorpusStage::Fixture(scratch))));
    }
    let current = open_corpus(target)?;
    if current.manifest() != expected.manifest() {
        return Err(invalid("published fixture differs from the committed fixture").into());
    }
    for split in &current.manifest().splits {
        verify_file(&target.join("raw").join(&split.raw.path), &split.raw)?;
        verify_file(&target.join(&split.index.path), &split.index)?;
    }
    Ok((current, None))
}

fn stage_tinystories(
    context: &mut ChildContext,
    parent: &Path,
    target: &Path,
    existing: bool,
) -> JobResult<(Corpus, Option<CorpusStage>)> {
    // The executor lease prevents overlapping children. Keep a job-scoped
    // directory so a reconciled retry can resume verified data or an exact
    // finished corpus. Only the fenced rename makes its contents visible.
    let root = if existing {
        require_dir(target)?;
        require_dir(&target.join("raw"))?;
        target.to_path_buf()
    } else {
        let path = parent.join(format!(".tinystories-v1-{}", context.job_id()));
        ensure_dir(&path)?;
        ensure_dir(&path.join("raw"))?;
        path
    };
    let job_id = context.job_id();
    let cancellation = context.cancellation_token();
    let mut gate = Gate::new(context);
    // Per-document permission exchanges would wait for thousands of fresh
    // meter readings. Poll cancellation at every boundary, meter by time.
    const PERMIT_INTERVAL: Duration = Duration::from_secs(2);
    let mut renew_at = Instant::now() + PERMIT_INTERVAL;
    let interrupted = || DatasetError::Io {
        path: PathBuf::new(),
        source: std::io::ErrorKind::Interrupted.into(),
    };
    let mut permit = || {
        if cancellation.is_cancelled() {
            return Err(interrupted());
        }
        if Instant::now() >= renew_at {
            gate.boundary(interrupted())?;
            renew_at = Instant::now() + PERMIT_INTERVAL;
        }
        Ok(())
    };
    let result = if existing {
        verify_tinystories_with_permit(
            &root,
            TINYSTORIES_VARIANT,
            TINYSTORIES_TEST_SEED,
            TINYSTORIES_TEST_DOCUMENTS,
            &mut permit,
        )
    } else {
        let mut last_report = 0;
        import_tinystories_with_permit(
            &root,
            TINYSTORIES_VARIANT,
            TINYSTORIES_TEST_SEED,
            TINYSTORIES_TEST_DOCUMENTS,
            &DownloadPolicy::default(),
            &mut |DownloadProgress {
                      file,
                      bytes_done,
                      bytes_total,
                  }| {
                if bytes_done < last_report
                    || bytes_done.saturating_sub(last_report) >= 64 << 20
                    || bytes_done == bytes_total
                {
                    tracing::info!(%job_id, file, bytes_done, bytes_total, "TinyStories download");
                    last_report = bytes_done;
                }
            },
            &mut permit,
        )
    };
    // Preserve the actual stop/permission failure rather than the I/O sentinel.
    gate.finish()?;
    let corpus = result?;
    if existing {
        return Ok((corpus, None));
    }
    sync_dir(&root)?;
    Ok((corpus, Some(CorpusStage::TinyStories(root))))
}

#[tracing::instrument(skip_all, fields(job_id = %context.job_id()), err)]
pub(crate) async fn train_tokenizer(context: ChildContext) -> JobResult {
    let JobSpec::TrainTokenizer {
        dataset_id,
        vocab_size,
        profile,
        max_documents,
    } = &context.envelope().spec
    else {
        return Err(invalid("train_tokenizer received a different job kind").into());
    };
    if *max_documents == Some(0) {
        return Err(invalid("max_documents must be positive").into());
    }
    let dataset_id = dataset_id.parse()?;
    let (vocab_size, max_documents) = (usize::try_from(*vocab_size)?, *max_documents);
    let profile = match profile {
        PretokenizerProfileName::LillmDefault => PretokenizerProfile::LillmDefault,
        PretokenizerProfileName::Qwen2 => PretokenizerProfile::Qwen2,
    };
    let db = open_registry(&context).await?;
    let registry = db.registry();
    let dataset = registry
        .get_dataset(dataset_id)
        .await?
        .ok_or_else(|| invalid("dataset is not registered"))?;
    let id = context.job_id();
    let created_at = context
        .claim()
        .record
        .created_at
        .ok_or_else(|| invalid("job lacks its registration time"))?;
    let registered = registry.get_tokenizer(id).await?;
    let (context, publication) = blocking(context, move |context| {
        check_running(context)?;
        let corpus = load_registered_corpus(context.home(), &dataset)?;
        let train = &corpus.manifest().splits[Split::Train as usize];
        if corpus.manifest().holdout != Holdout::Committed
            || corpus.manifest().dataset_id != FIXTURE_ID
        {
            return Err(invalid(
                "the CPU fixture worker only trains tokenizers on the committed fixture corpus",
            )
            .into());
        }
        let count = max_documents
            .unwrap_or(train.documents)
            .min(train.documents);
        let count = usize::try_from(count)?;
        let documents = corpus.documents(Split::Train)?;
        let mut gate = Gate::new(context);
        let mut read_failure = None;
        let mut documents = documents.take(count);
        let docs = std::iter::from_fn(|| {
            if gate.boundary(()).is_err() {
                return None;
            }
            match documents.next()? {
                Ok(document) => Some(document.text),
                Err(error) => {
                    read_failure = Some(error);
                    None
                }
            }
        });
        let trained = BpeTokenizer::train_from_docs(docs, vocab_size, profile);
        gate.finish()?;
        if let Some(error) = read_failure {
            return Err(error.into());
        }
        let tokenizer = trained?
            .with_source_dataset(dataset_id.to_string(), &train.documents_sha256)
            .with_trained_at(created_at);
        let parent = context.home().join("tokenizers");
        ensure_dir(&parent)?;
        let target = parent.join(id.to_string());
        let scratch = Scratch::new(&parent, context.attempt_id())?;
        let manifest = tokenizer.save(scratch.path())?;
        let existing = present(&target)?;
        if existing {
            let current = read_tokenizer_manifest(&target)?;
            if current != manifest
                || registered
                    .as_ref()
                    .is_some_and(|record| record.dataset_id != Some(dataset_id))
            {
                return Err(invalid(
                    "published tokenizer differs from the requested training result",
                )
                .into());
            }
            if let Some(record) = &registered {
                load_registered_tokenizer(context.home(), record)?;
            } else {
                BpeTokenizer::load(&target)?;
            }
            sync_dir(&parent)?;
        } else if registered.is_some() {
            return Err(invalid("registered tokenizer directory is missing").into());
        }
        if registered.is_some() {
            return Ok(None);
        }
        let record = TokenizerRecord {
            id,
            name: format!("LiLLM byte BPE ({})", manifest.vocab_size),
            dataset_id: Some(dataset_id),
            status: ResourceStatus::Ready,
            manifest_json: serde_json::to_value(&manifest)?,
            created_at,
        };
        Ok(Some((target, (!existing).then_some(scratch), record)))
    })
    .await?;

    if let Some((target, scratch, record)) = publication {
        let registry = registry.for_attempt(context.claim());
        if let Some(scratch) = scratch {
            registry
                .publish_for_attempt(&target, || {
                    check_running(&context)?;
                    publish_dir(scratch.path(), &target)
                })
                .await?;
        }
        check_running(&context)?;
        registry.insert_tokenizer(&record).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_byte_cap_covers_both_pinned_files_but_not_fixture_data() {
        assert!(
            validate_download_cap(DatasetSource::TinyStories, Some(1_943_728_837)).is_err(),
            "a cap that cannot fit both upstream files must fail before staging"
        );
        assert!(
            validate_download_cap(DatasetSource::TinyStories, Some(1_943_728_838)).is_ok(),
            "the exact total is enough; test and validation share their raw file"
        );
        assert!(
            validate_download_cap(DatasetSource::Fixture, Some(FIXTURE_BYTES)).is_ok()
                && validate_download_cap(DatasetSource::Fixture, Some(FIXTURE_BYTES - 1)).is_err(),
            "the fixture has its own cap and does not inherit the upstream pin"
        );
    }
}
