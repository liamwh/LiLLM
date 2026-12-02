use std::num::{NonZeroU8, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};

use lillm_core::config::ModelConfig;
use lillm_data::batching::{BatchConfig, CurriculumPlan};
use lillm_data::curriculum::{DifficultyScores, load_difficulty};
use lillm_data::dataset::{CorpusManifest, Split};
use lillm_data::prepared::verify_source;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_registry::specs::DeviceSelection;
use lillm_registry::{CheckpointRecord, JobKind, Registry, RunRecord};
use lillm_train::checkpoint::{self, Lineage, Manifest};
use lillm_train::config::{DataIdentity, DeviceConfig, SamplingConfig, Sha256Digest, TrainConfig};
use lillm_train::pretrain::{BatchSource, ShardSource};
use uuid::Uuid;

use super::{Result, invalid};
use crate::data_jobs::{PreparedDataset, load_registered_corpus, load_registered_tokenizer};

pub(super) fn check_device(recipe: DeviceConfig, envelope: DeviceSelection) -> Result<()> {
    match (recipe, envelope) {
        (DeviceConfig::Cpu, DeviceSelection::Cpu) => Ok(()),
        (DeviceConfig::Cuda { .. }, DeviceSelection::Cuda) => {
            Err(invalid("CUDA training and evaluation are not wired yet"))
        }
        _ => Err(invalid("recipe device must match the admitted device")),
    }
}

pub(super) fn match_run(
    run: &RunRecord,
    kind: JobKind,
    model: &ModelConfig,
    seed: u64,
) -> Result<()> {
    if run.kind != kind || run.config_digest != model.digest() || run.seed != seed {
        return Err(invalid(
            "run kind, model digest or seed disagrees with the immutable registry record",
        ));
    }
    Ok(())
}

pub(super) async fn get_run(registry: &Registry<'_>, id: Uuid) -> Result<RunRecord> {
    registry
        .get_run(id)
        .await?
        .ok_or_else(|| invalid(format!("run {id} not found")))
}

pub(super) fn lineage(run: &RunRecord, job_id: Uuid) -> Result<Lineage> {
    if run.base_checkpoint_id.is_some() || run.parent_run_id.is_some() {
        return Err(invalid(
            "pretraining forks are not supported by the CPU baseline",
        ));
    }
    if run.attempt_count == 0 {
        return Err(invalid(
            "the registry has not started an attempt for this run",
        ));
    }
    Ok(Lineage {
        run_id: run.id,
        job_id,
        attempt: run.attempt_count,
        parent: None,
    })
}

pub(super) struct Tokenizer {
    pub model: BpeTokenizer,
    pub digest: Sha256Digest,
}

impl Tokenizer {
    pub(super) async fn load(home: &Path, registry: &Registry<'_>, id: Uuid) -> Result<Self> {
        let record = registry
            .get_tokenizer(id)
            .await?
            .ok_or_else(|| invalid(format!("tokenizer {id} not found")))?;
        let model = load_registered_tokenizer(home, &record)?;
        let digest = model.digest()?.into();
        Ok(Self { model, digest })
    }

    pub(super) fn check(&self, model: &ModelConfig, digest: Sha256Digest) -> Result<()> {
        if self.digest != digest || model.shape().vocab_size != self.model.vocab_size() {
            return Err(invalid(
                "registry tokenizer, recipe digest and model vocabulary must agree",
            ));
        }
        Ok(())
    }
}

pub(super) struct Prepared {
    corpus: CorpusManifest,
    collection: PreparedDataset,
    pub tokenizer: Tokenizer,
}

impl Prepared {
    pub(super) async fn open(
        home: &Path,
        registry: &Registry<'_>,
        dataset: Uuid,
        tokenizer: Uuid,
    ) -> Result<Self> {
        let record = registry
            .get_dataset(dataset)
            .await?
            .ok_or_else(|| invalid(format!("dataset {dataset} not found")))?;
        let corpus = load_registered_corpus(home, &record)?.manifest().clone();
        let tokenizer_bits = Tokenizer::load(home, registry, tokenizer).await?;
        let collection = PreparedDataset::open(home, dataset, tokenizer)?;
        Ok(Self {
            corpus,
            collection,
            tokenizer: tokenizer_bits,
        })
    }

    pub(super) fn sequence_len(&self) -> u32 {
        self.collection.manifest.sequence_len()
    }

    pub(super) fn identity(&self, split: Split) -> Result<DataIdentity> {
        Ok(DataIdentity {
            dataset: self.checked_shards(split)?.digest().into(),
            tokenizer: self.tokenizer.digest,
        })
    }

    fn checked_shards(&self, split: Split) -> Result<lillm_data::shards::ShardSet> {
        let shards = self.collection.open_split(split)?;
        verify_source(
            split,
            shards.manifest(),
            &self.corpus,
            self.tokenizer.digest.into(),
            self.tokenizer.model.vocab_size(),
        )?;
        Ok(shards)
    }

    pub(super) fn difficulty(&self, buckets: NonZeroU8) -> Result<DifficultyScores> {
        let train = self.checked_shards(Split::Train)?;
        Ok(load_difficulty(
            &self.collection.difficulty_cache(buckets),
            &train,
            buckets,
        )?)
    }

    pub(super) fn training_source(
        &self,
        config: &TrainConfig,
        epochs: NonZeroUsize,
    ) -> Result<ShardSource<'_>> {
        let plan = self.batch_plan(config.micro_batch_rows, config.seeds.weights, epochs)?;
        self.shard_source(
            &config.model,
            config.data,
            Split::Train,
            plan,
            config.sampling,
        )
    }

    pub(super) fn source(
        &self,
        model: &ModelConfig,
        identity: DataIdentity,
        split: Split,
        rows: NonZeroU64,
        seed: u64,
        epochs: NonZeroUsize,
    ) -> Result<ShardSource<'_>> {
        let plan = self.batch_plan(rows, seed, epochs)?;
        self.shard_source(model, identity, split, plan, None)
    }

    pub(super) fn statistical_source(
        &self,
        split: Split,
        rows: NonZeroU64,
        seed: u64,
        epochs: NonZeroUsize,
    ) -> Result<ShardSource<'_>> {
        let plan = self.batch_plan(rows, seed, epochs)?;
        ShardSource::new(self.checked_shards(split)?, plan, &self.tokenizer.model)
    }

    fn batch_plan(&self, rows: NonZeroU64, seed: u64, epochs: NonZeroUsize) -> Result<BatchConfig> {
        Ok(BatchConfig {
            rows: NonZeroUsize::try_from(usize::try_from(rows.get())?)?,
            sequence_len: NonZeroUsize::try_from(self.sequence_len() as usize)?,
            seed,
            epochs,
        })
    }

    fn shard_source(
        &self,
        model: &ModelConfig,
        identity: DataIdentity,
        split: Split,
        plan: BatchConfig,
        sampling: Option<SamplingConfig>,
    ) -> Result<ShardSource<'_>> {
        self.tokenizer.check(model, identity.tokenizer)?;
        if plan.sequence_len.get() != model.shape().context_length {
            return Err(invalid(
                "prepared shard context does not match model context",
            ));
        }
        let shards = self.checked_shards(split)?;
        let sampling = sampling.unwrap_or_default();
        let curriculum = sampling
            .curriculum
            .map(|recipe| -> Result<_> {
                let scores = load_difficulty(
                    &self.collection.difficulty_cache(recipe.buckets),
                    &shards,
                    recipe.buckets,
                )?;
                if Sha256Digest::from(scores.digest()) != recipe.scores_sha256 {
                    return Err(invalid(
                        "curriculum score digest disagrees with the immutable recipe",
                    ));
                }
                Ok(CurriculumPlan::new(scores, recipe.warmup_raw_targets))
            })
            .transpose()?;
        let source = ShardSource::with_sampling(
            shards,
            plan,
            &self.tokenizer.model,
            curriculum,
            sampling.fixed_windows,
        )?;
        if source.identity() != identity {
            return Err(invalid(
                "shard-set and tokenizer digests disagree with recipe",
            ));
        }
        Ok(source)
    }
}

pub(super) fn training_recipe(toml: &str, envelope: DeviceSelection) -> Result<TrainConfig> {
    let config: TrainConfig = toml::from_str(toml)?;
    check_device(config.device, envelope)?;
    config.validate()?;
    Ok(config)
}

pub(super) struct RegisteredCheckpoint {
    pub record: CheckpointRecord,
    pub path: PathBuf,
}

impl RegisteredCheckpoint {
    pub(super) async fn lookup(home: &Path, registry: &Registry<'_>, id: Uuid) -> Result<Self> {
        let record = registry
            .get_checkpoint(id)
            .await?
            .ok_or_else(|| invalid(format!("checkpoint {id} not found")))?;
        if !record.verified {
            return Err(invalid(format!(
                "checkpoint {id} is not registered as verified"
            )));
        }
        let digest = record.path_digest.parse::<Sha256Digest>()?;
        let root = home.join("checkpoints");
        let path = root.join(digest.to_string());
        require_checkpoint_dir(&root)?;
        require_checkpoint_dir(&path)?;
        Ok(Self { record, path })
    }

    pub(super) fn check(&self, manifest: &Manifest) -> Result<()> {
        let record = &self.record;
        if manifest.checkpoint_id != record.id
            || manifest.metadata.lineage.run_id != record.run_id
            || manifest.metadata.lineage.job_id != record.job_id
            || manifest.metadata.step.get() != record.optimizer_step
            || checkpoint_kind(manifest.metadata.kind) != record.kind
            || checkpoint_bytes(&self.path, manifest)? != record.bytes
        {
            return Err(invalid(
                "verified checkpoint manifest disagrees with registry provenance",
            ));
        }
        Ok(())
    }
}

pub(super) fn require_checkpoint_dir(path: &Path) -> Result<()> {
    if !std::fs::symlink_metadata(path)?.is_dir() {
        return Err(invalid(format!(
            "checkpoint path {} is not a directory",
            path.display()
        )));
    }
    Ok(())
}

pub(super) fn checkpoint_bytes(path: &Path, manifest: &Manifest) -> Result<u64> {
    let bytes = std::fs::symlink_metadata(path.join("manifest.json"))?.len();
    let files = manifest.files;
    [
        files.model.bytes,
        files.optimizer.bytes,
        files.state.bytes,
        files.adapters.map_or(0, |f| f.bytes),
        files.ema.map_or(0, |f| f.bytes),
    ]
    .into_iter()
    .try_fold(bytes, u64::checked_add)
    .ok_or_else(|| invalid("checkpoint byte count overflow"))
}

pub(super) fn checkpoint_kind(kind: checkpoint::CheckpointKind) -> &'static str {
    match kind {
        checkpoint::CheckpointKind::Initial => "initial",
        checkpoint::CheckpointKind::Periodic => "periodic",
        checkpoint::CheckpointKind::Best => "best",
        checkpoint::CheckpointKind::Terminal { .. } => "final",
    }
}
