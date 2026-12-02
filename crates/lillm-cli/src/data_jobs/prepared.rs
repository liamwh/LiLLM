use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::num::NonZeroU8;
use std::path::{Path, PathBuf};

use lillm_data::curriculum::{DifficultyError, load_difficulty, prepare_difficulty};
use lillm_data::dataset::Split;
use lillm_data::prepared::{PreparedManifest, document_limit, validate_options};
use lillm_data::shards::{BuildOptions, ShardError, ShardSet, build_shards_with_permit};
use lillm_registry::specs::JobSpec;
use lillm_train::worker::ChildContext;
use uuid::Uuid;

use super::{
    Gate, JobResult, MANIFEST, Scratch, blocking, check_running, ensure_dir, invalid,
    load_registered_corpus, load_registered_tokenizer, open_registry, present, publish_dir,
    require_dir, require_file, sync_dir,
};

pub(crate) struct PreparedDataset {
    pub(crate) manifest: PreparedManifest,
    root: PathBuf,
}

impl PreparedDataset {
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
        let manifest: PreparedManifest =
            serde_json::from_reader(BufReader::new(File::open(path)?))?;
        manifest.validate_identity(&dataset_id.to_string(), &tokenizer_id.to_string())?;
        Ok(Self { manifest, root })
    }

    pub(crate) fn open_split(&self, split: Split) -> JobResult<ShardSet> {
        let root = self.root.join(split.name());
        require_dir(&root)?;
        require_file(&root.join(MANIFEST))?;
        let set = ShardSet::open(&root)?;
        self.manifest
            .verify_shards(split, set.manifest(), set.digest())?;
        Ok(set)
    }

    pub(crate) fn difficulty_cache(&self, buckets: NonZeroU8) -> PathBuf {
        difficulty_cache(&self.root, buckets)
    }

    fn verify_replay(
        &self,
        expected: &PreparedManifest,
        mut permit: impl FnMut() -> JobResult,
    ) -> JobResult {
        if !self.manifest.same_preparation(expected) {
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
        let mut manifest = PreparedManifest::new(
            dataset_id.to_string(),
            tokenizer_id.to_string(),
            corpus.manifest(),
            tokenizer.digest()?,
            seq_len,
            max_doc_tokens,
            max_documents,
        )?;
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
            let existing = PreparedDataset::open(context.home(), dataset_id, tokenizer_id)?;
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
                    max_documents: document_limit(split, max_documents),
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
                manifest.record_shards(split, set.digest());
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
