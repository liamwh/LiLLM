use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::num::NonZeroU8;
use std::path::{Path, PathBuf};

use lillm_data::curriculum::{DifficultyError, load_difficulty, prepare_difficulty};
use lillm_data::dataset::{CorpusManifest, Split};
use lillm_data::shards::{BuildOptions, ShardError, ShardSet, build_shards_with_permit};
use lillm_registry::specs::JobSpec;
use lillm_train::worker::ChildContext;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{
    Gate, JobResult, MANIFEST, Scratch, blocking, check_running, ensure_dir, hex_digest, invalid,
    load_registered_corpus, load_registered_tokenizer, open_registry, present, publish_dir,
    require_dir, require_file, sync_dir,
};

const FORMAT: &str = "lillm.prepared-dataset.v1";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreparedManifest {
    format: String,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    source_documents: SplitDigests,
    tokenizer_json_sha256: String,
    pub(crate) seq_len: u32,
    pub(crate) max_doc_tokens: u32,
    pub(crate) max_documents: Option<u64>,
    splits: SplitDigests,
    #[serde(skip)]
    root: PathBuf,
}

#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitDigests {
    train: String,
    valid: String,
    test: String,
}

impl SplitDigests {
    fn get(&self, split: Split) -> &str {
        match split {
            Split::Train => &self.train,
            Split::Validation => &self.valid,
            Split::Test => &self.test,
        }
    }

    fn set(&mut self, split: Split, digest: String) {
        *match split {
            Split::Train => &mut self.train,
            Split::Validation => &mut self.valid,
            Split::Test => &mut self.test,
        } = digest;
    }

    fn source(manifest: &CorpusManifest) -> Self {
        let mut digests = Self::default();
        for entry in &manifest.splits {
            digests.set(entry.split, entry.documents_sha256.clone());
        }
        digests
    }
}

impl PreparedManifest {
    pub(crate) fn open(home: &Path, dataset_id: Uuid, tokenizer_id: Uuid) -> JobResult<Self> {
        let datasets = home.join("datasets");
        let dataset = datasets.join(dataset_id.to_string());
        let shards = dataset.join("shards");
        let root = shards.join(tokenizer_id.to_string());
        for path in [&datasets, &dataset, &shards, &root] {
            require_dir(path)?;
        }
        let path = root.join(MANIFEST);
        require_file(&path)?;
        let mut manifest: Self = serde_json::from_reader(BufReader::new(File::open(path)?))?;
        if manifest.format != FORMAT
            || manifest.dataset_id != dataset_id
            || manifest.tokenizer_id != tokenizer_id
        {
            return Err(invalid("prepared dataset manifest identity mismatch").into());
        }
        validate_options(
            manifest.seq_len,
            manifest.max_doc_tokens,
            manifest.max_documents,
        )?;
        manifest.root = root;
        Ok(manifest)
    }

    pub(crate) fn open_split(&self, split: Split) -> JobResult<ShardSet> {
        let root = self.root.join(split.name());
        require_dir(&root)?;
        require_file(&root.join(MANIFEST))?;
        let set = ShardSet::open(&root)?;
        let manifest = set.manifest();
        if manifest.split != split
            || manifest.source_documents_sha256 != self.source_documents.get(split)
            || hex_digest(manifest.tokenizer_sha256) != self.tokenizer_json_sha256
            || manifest.build.max_documents != train_limit(split, self.max_documents)
            || manifest.build.max_document_tokens != Some(self.max_doc_tokens)
            || hex_digest(set.digest()) != self.splits.get(split)
        {
            return Err(invalid(format!(
                "prepared {} shard manifest does not match the collection",
                split.name()
            ))
            .into());
        }
        Ok(set)
    }

    pub(crate) fn difficulty_cache(&self, buckets: NonZeroU8) -> PathBuf {
        difficulty_cache(&self.root, buckets)
    }

    fn verify_replay(&self, expected: &Self, mut permit: impl FnMut() -> JobResult) -> JobResult {
        if self.seq_len != expected.seq_len
            || self.max_doc_tokens != expected.max_doc_tokens
            || self.max_documents != expected.max_documents
            || self.tokenizer_json_sha256 != expected.tokenizer_json_sha256
            || self.source_documents != expected.source_documents
        {
            return Err(invalid(
                "this dataset/tokenizer pair already has a different immutable preparation",
            )
            .into());
        }
        for split in Split::ALL {
            let set = self.open_split(split)?;
            for index in 0..set.manifest().shards.len() {
                permit()?;
                set.open_shard(index)?;
            }
        }
        Ok(())
    }
}

fn difficulty_cache(root: &Path, buckets: NonZeroU8) -> PathBuf {
    root.join("difficulty").join(buckets.to_string())
}

fn train_limit(split: Split, limit: Option<u64>) -> Option<u64> {
    if split == Split::Train { limit } else { None }
}

fn validate_options(
    seq_len: u32,
    max_doc_tokens: u32,
    max_documents: Option<u64>,
) -> std::io::Result<()> {
    if !(1..=4096).contains(&seq_len)
        || !(seq_len.max(3)..=32_768).contains(&max_doc_tokens)
        || max_documents == Some(0)
    {
        return Err(invalid(
            "invalid sequence length, document token bound or zero training document limit",
        ));
    }
    Ok(())
}

#[tracing::instrument(skip_all, fields(job_id = %context.job_id()), err)]
pub(crate) async fn prepare_dataset(context: ChildContext) -> JobResult {
    let JobSpec::PrepareDataset {
        dataset_id,
        tokenizer_id,
        seq_len,
        max_doc_tokens,
        max_documents,
        difficulty_buckets,
    } = &context.envelope().spec
    else {
        return Err(invalid("prepare_dataset received a different job kind").into());
    };
    let (dataset_id, tokenizer_id) = (dataset_id.parse::<Uuid>()?, tokenizer_id.parse::<Uuid>()?);
    let difficulty_buckets = *difficulty_buckets;
    let (seq_len, max_doc_tokens, max_documents) = (*seq_len, *max_doc_tokens, *max_documents);
    validate_options(seq_len, max_doc_tokens, max_documents)?;
    let db = open_registry(&context).await?;
    let registry = db.registry();
    let dataset = registry
        .get_dataset(dataset_id)
        .await?
        .ok_or_else(|| invalid("dataset is not registered"))?;
    let tokenizer = registry
        .get_tokenizer(tokenizer_id)
        .await?
        .ok_or_else(|| invalid("tokenizer is not registered"))?;
    let (context, staged) = blocking(context, move |context| {
        let corpus = load_registered_corpus(context.home(), &dataset)?;
        let tokenizer = load_registered_tokenizer(context.home(), &tokenizer)?;
        let parent = context
            .home()
            .join("datasets")
            .join(dataset_id.to_string())
            .join("shards");
        ensure_dir(&parent)?;
        let target = parent.join(tokenizer_id.to_string());
        let mut manifest = PreparedManifest {
            format: FORMAT.into(),
            dataset_id,
            tokenizer_id,
            source_documents: SplitDigests::source(corpus.manifest()),
            tokenizer_json_sha256: hex_digest(tokenizer.digest()?),
            seq_len,
            max_doc_tokens,
            max_documents,
            splits: SplitDigests::default(),
            root: target.clone(),
        };
        let attempt_id = context.attempt_id();
        // One nonblocking advisory lock per pair protects the immutable publication.
        // Only a live claim can make staged files visible to readers.
        let lock_path = parent.join(format!(".{tokenizer_id}.lock"));
        if present(&lock_path)? {
            require_file(&lock_path)?;
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        lock.try_lock().map_err(std::io::Error::from)?;
        if present(&target)? {
            let existing = PreparedManifest::open(context.home(), dataset_id, tokenizer_id)?;
            let mut gate = Gate::new(context);
            let result = (|| -> JobResult<_> {
                existing.verify_replay(&manifest, || Ok(gate.boundary(ShardError::Cancelled)?))?;
                let Some(buckets) = difficulty_buckets else {
                    sync_dir(&parent)?;
                    return Ok(None);
                };
                let cache = existing.difficulty_cache(buckets);
                let difficulty = target.join("difficulty");
                ensure_dir(&difficulty)?;
                let train = existing.open_split(Split::Train)?;
                if present(&cache)? {
                    require_dir(&cache)?;
                    gate.boundary(DifficultyError::Cancelled)?;
                    load_difficulty(&cache, &train, buckets)?;
                    return Ok(None);
                }
                let scratch = Scratch::new(&difficulty, attempt_id)?;
                prepare_difficulty(scratch.path(), &corpus, &train, buckets, &mut || {
                    gate.boundary(DifficultyError::Cancelled)
                })?;
                sync_dir(scratch.path())?;
                Ok(Some((lock, scratch, cache)))
            })();
            gate.finish()?;
            return result;
        }
        let scratch = Scratch::new(&parent, attempt_id)?;
        let mut gate = Gate::new(context);
        let result = (|| -> JobResult {
            for split in Split::ALL {
                let options = BuildOptions {
                    max_documents: train_limit(split, max_documents),
                    max_document_tokens: Some(max_doc_tokens),
                    ..BuildOptions::default()
                };
                let split_root = scratch.path().join(split.name());
                let set = build_shards_with_permit(
                    &split_root,
                    &corpus,
                    &tokenizer,
                    split,
                    options,
                    &mut || gate.boundary(ShardError::Cancelled),
                )?;
                manifest.splits.set(split, hex_digest(set.digest()));
                if split == Split::Train
                    && let Some(buckets) = difficulty_buckets
                {
                    let cache = difficulty_cache(scratch.path(), buckets);
                    prepare_difficulty(&cache, &corpus, &set, buckets, &mut || {
                        gate.boundary(DifficultyError::Cancelled)
                    })?;
                    sync_dir(&scratch.path().join("difficulty"))?;
                }
            }
            Ok(())
        })();
        gate.finish()?;
        result?;
        let mut writer = BufWriter::new(File::create(scratch.path().join(MANIFEST))?);
        serde_json::to_writer_pretty(&mut writer, &manifest)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        sync_dir(scratch.path())?;
        Ok(Some((lock, scratch, target)))
    })
    .await?;

    if let Some((_lock, scratch, target)) = staged {
        registry
            .for_attempt(context.claim())
            .publish_for_attempt(&target, || {
                check_running(&context)?;
                publish_dir(scratch.path(), &target)
            })
            .await?;
    }
    Ok(())
}
