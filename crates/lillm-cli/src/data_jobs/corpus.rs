use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use lillm_data::dataset::{Corpus, Holdout, Split, download::verify_file, import_fixture};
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
    if source == DatasetSource::TinyStories {
        return Err(invalid(
            "pinned TinyStories download is not enabled in the CPU fixture worker",
        )
        .into());
    }
    if max_bytes.is_some_and(|cap| cap < FIXTURE_BYTES) {
        return Err(invalid(format!(
            "fixture requires {FIXTURE_BYTES} raw bytes, exceeding max_bytes"
        ))
        .into());
    }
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
        // The entire committed fixture is less than 25 KiB. Acquisition and
        // corpus validation fit one bounded permit without any network I/O.
        let scratch = Scratch::new(&parent, context.attempt_id())?;
        let expected = import_fixture(scratch.path())?;
        sync_dir(scratch.path())?;
        let existing = present(&target)?;
        if existing {
            let current = if let Some(record) = &registered {
                load_registered_corpus(context.home(), record)?
            } else {
                open_corpus(&target)?
            };
            if current.manifest() != expected.manifest() {
                return Err(invalid("published fixture differs from the committed fixture").into());
            }
            for split in &current.manifest().splits {
                verify_file(&target.join("raw").join(&split.raw.path), &split.raw)?;
                verify_file(&target.join(&split.index.path), &split.index)?;
            }
            sync_dir(&parent)?;
        } else if registered.is_some() {
            return Err(invalid("registered fixture directory is missing").into());
        }
        if registered.is_some() {
            return Ok(None);
        }
        let record = DatasetRecord {
            id,
            name: "LiLLM fixture".into(),
            status: ResourceStatus::Ready,
            manifest_json: serde_json::to_value(expected.manifest())?,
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
        registry.insert_dataset(&record).await?;
    }
    Ok(())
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
