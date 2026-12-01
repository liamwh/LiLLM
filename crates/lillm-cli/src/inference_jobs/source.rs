use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use burn::prelude::Device;
use lillm_core::model::Model;
use lillm_data::dataset::{Corpus, CorpusManifest, Split};
use lillm_data::tokenizer::BpeTokenizer;
use lillm_registry::{CheckpointRecord, Db, ResourceStatus};
use lillm_train::checkpoint::{self, Manifest, Stage};
use lillm_train::config::Sha256Digest;
use uuid::Uuid;

use crate::data_jobs::{PreparedManifest, load_registered_corpus};

use super::{JobResult, invalid};

const MAX_METADATA: u64 = 16 * 1024 * 1024;

pub(super) struct Source {
    path: PathBuf,
    pub record: CheckpointRecord,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    pub digest: Sha256Digest,
    pub manifest: Manifest,
    pub tokenizer: BpeTokenizer,
}

impl Source {
    // Verify the exact registry digest before trusting paths, architecture or
    // tokenizer provenance. The native loader then verifies each payload.
    pub async fn resolve(db: &Db, home: &Path, id: Uuid) -> JobResult<Self> {
        let registry = db.registry();
        let record = registry
            .get_checkpoint(id)
            .await?
            .filter(|record| record.verified)
            .ok_or_else(|| invalid(format!("checkpoint {id} is not registered and verified")))?;
        let digest: Sha256Digest = record.path_digest.parse()?;
        let path = managed_dir(
            home,
            Path::new("checkpoints").join(digest.to_string()).as_path(),
        )?;
        let bytes = read_metadata(&path.join("manifest.json"))?;
        if Sha256Digest::of(&bytes) != digest {
            return Err(invalid("checkpoint path digest does not match manifest bytes").into());
        }
        let manifest: Manifest = serde_json::from_slice(&bytes)?;
        let metadata = &manifest.metadata;
        if manifest.checkpoint_id != id
            || metadata.lineage.run_id != record.run_id
            || metadata.lineage.job_id != record.job_id
            || metadata.step.get() != record.optimizer_step
            || metadata.model.digest() != manifest.architecture_digest
        {
            return Err(invalid("checkpoint manifest disagrees with the registry").into());
        }
        let run = registry
            .get_run(record.run_id)
            .await?
            .ok_or_else(|| invalid("checkpoint source run is missing"))?;
        if run.config_digest != manifest.architecture_digest {
            return Err(invalid("run and checkpoint architecture digests disagree").into());
        }
        let entry = registry
            .get_tokenizer(run.tokenizer_id)
            .await?
            .filter(|entry| entry.status == ResourceStatus::Ready)
            .ok_or_else(|| invalid("checkpoint tokenizer is not ready"))?;
        let tokenizer_path =
            managed_dir(home, &Path::new("tokenizers").join(entry.id.to_string()))?;
        let tokenizer_manifest = read_metadata(&tokenizer_path.join("manifest.json"))?;
        if serde_json::from_slice::<serde_json::Value>(&tokenizer_manifest)? != entry.manifest_json
        {
            return Err(invalid("tokenizer manifest disagrees with the registry").into());
        }
        let tokenizer_bytes = read_metadata(&tokenizer_path.join("tokenizer.json"))?;
        if Sha256Digest::of(&tokenizer_bytes) != metadata.data.tokenizer {
            return Err(invalid("tokenizer digest does not match checkpoint provenance").into());
        }
        let tokenizer = BpeTokenizer::from_saved_bytes(&tokenizer_bytes, &tokenizer_manifest)?;
        if tokenizer.vocab_size() != metadata.model.shape().vocab_size {
            return Err(
                invalid("tokenizer vocabulary does not match checkpoint architecture").into(),
            );
        }
        Ok(Self {
            path,
            record,
            dataset_id: run.dataset_id,
            tokenizer_id: run.tokenizer_id,
            digest,
            manifest,
            tokenizer,
        })
    }

    pub fn load(&self, device: &Device) -> JobResult<Model> {
        let (model, manifest) = checkpoint::load_model(&self.path, device)?;
        if manifest != self.manifest {
            return Err(
                invalid("checkpoint changed between provenance check and native load").into(),
            );
        }
        device.sync()?;
        Ok(model)
    }

    pub async fn licence(&self, db: &Db) -> JobResult<String> {
        let record = db
            .registry()
            .get_dataset(self.dataset_id)
            .await?
            .ok_or_else(|| invalid("checkpoint source dataset is missing"))?;
        let registered: CorpusManifest = serde_json::from_value(record.manifest_json)?;
        let provenance = registered.provenance;
        Ok(format!(
            "Training corpus: {} ({}, revision {}). Dataset licence: {} ({}). \
             Check the corpus and tokenizer terms before redistributing this model.",
            provenance.source,
            provenance.url,
            provenance.revision,
            provenance.licence,
            provenance.licence_url,
        ))
    }

    pub async fn held_out_corpus(&self, db: &Db, home: &Path) -> JobResult<Corpus> {
        if self.manifest.metadata.stage != Stage::Pretrain {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "PTQ cannot establish test-split isolation for this training stage",
            )
            .into());
        }
        let dataset = db
            .registry()
            .get_dataset(self.dataset_id)
            .await?
            .ok_or_else(|| invalid("checkpoint source dataset is missing"))?;
        let corpus = load_registered_corpus(home, &dataset)?;
        // Tie the raw held-out corpus to the immutable train shards actually
        // used by the checkpoint, not just the current run's dataset UUID.
        let prepared = PreparedManifest::open(home, self.dataset_id, self.tokenizer_id)?;
        let train = prepared.open_split(Split::Train)?;
        let manifest = train.manifest();
        let original = corpus.manifest();
        if Sha256Digest::from(train.digest()) != self.manifest.metadata.data.dataset
            || Sha256Digest::from(manifest.tokenizer_sha256)
                != self.manifest.metadata.data.tokenizer
            || manifest.dataset_id != original.dataset_id
            || manifest.provenance != original.provenance
            || manifest.source_documents_sha256
                != original.splits[Split::Train as usize].documents_sha256
        {
            return Err(
                invalid("held-out corpus does not match the checkpoint's training shards").into(),
            );
        }
        Ok(corpus)
    }
}

pub(super) fn managed_dir(home: &Path, relative: &Path) -> JobResult<PathBuf> {
    let mut path = home.to_path_buf();
    for component in relative.components() {
        let std::path::Component::Normal(name) = component else {
            return Err(invalid("invalid managed directory component").into());
        };
        path.push(name);
        if !fs::symlink_metadata(&path)?.is_dir() {
            return Err(invalid(format!(
                "managed path is not a directory: {}",
                path.display()
            ))
            .into());
        }
    }
    Ok(path)
}

pub(super) fn read_metadata(path: &Path) -> JobResult<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() > MAX_METADATA {
        return Err(invalid(format!("not a bounded metadata file: {}", path.display())).into());
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    File::open(path)?
        .take(MAX_METADATA + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != metadata.len() {
        return Err(invalid(format!("metadata length changed: {}", path.display())).into());
    }
    Ok(bytes)
}
