use std::num::{NonZeroU8, NonZeroUsize};
use std::path::Path;

use lillm_core::{config::ModelConfig, registry::count_unique_parameters};
use lillm_data::dataset::Split;
use lillm_registry::specs::DeviceSelection;
use lillm_registry::{JobKind, JobStatus, ModelConfigRecord, Registry, RunRecord};
use lillm_train::config::{DataIdentity, Sha256Digest};
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use super::inputs::{self, Prepared};
use super::{Result, invalid};

#[derive(Serialize)]
pub(crate) struct PreparedInputs {
    seq_len: u32,
    vocab_size: usize,
    train: DataIdentity,
    validation: DataIdentity,
    test: DataIdentity,
    #[serde(skip_serializing_if = "Option::is_none")]
    difficulty: Option<DifficultyPreview>,
}

#[derive(Serialize)]
struct DifficultyPreview {
    sha256: Sha256Digest,
    #[serde(flatten)]
    metadata: lillm_data::curriculum::DifficultyMetadata,
}

/// Resolve the exact digests a recipe must bind, without running a job.
pub(crate) async fn inspect_prepared(
    home: &Path,
    registry: &Registry<'_>,
    dataset: Uuid,
    tokenizer: Uuid,
    difficulty_buckets: Option<NonZeroU8>,
) -> Result<PreparedInputs> {
    let prepared = Prepared::open(home, registry, dataset, tokenizer).await?;
    Ok(PreparedInputs {
        seq_len: prepared.sequence_len(),
        vocab_size: prepared.tokenizer.model.vocab_size(),
        train: prepared.identity(Split::Train)?,
        validation: prepared.identity(Split::Validation)?,
        test: prepared.identity(Split::Test)?,
        difficulty: difficulty_buckets
            .map(|buckets| -> Result<_> {
                let scores = prepared.difficulty(buckets)?;
                Ok(DifficultyPreview {
                    sha256: scores.digest().into(),
                    metadata: scores.metadata().clone(),
                })
            })
            .transpose()?,
    })
}

/// Register a new random-init CPU run. Registration does not enqueue or train;
/// the subsequent submission still goes through shared admission and a worker.
pub(crate) async fn create_pretrain_run(
    home: &Path,
    registry: &Registry<'_>,
    config_toml: String,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    experiment: Option<Uuid>,
) -> Result<RunRecord> {
    let config = inputs::training_recipe(&config_toml, DeviceSelection::Cpu)?;
    if let Some(id) = experiment {
        lillm_server::verify_experiment_candidate(
            registry,
            id,
            dataset_id,
            tokenizer_id,
            &config,
            &config_toml,
        )
        .await?;
    }
    let prepared = Prepared::open(home, registry, dataset_id, tokenizer_id).await?;
    prepared.training_source(&config, NonZeroUsize::MIN)?;
    let model = config.model;
    if let Some(validation) = config.validation {
        prepared.source(
            &model,
            validation.data,
            Split::Validation,
            config.micro_batch_rows,
            config.seeds.weights,
            NonZeroUsize::MIN,
        )?;
    }
    let digest = model.digest();
    let config_json = serde_json::to_value(&model)?;
    let family = config_json["family"]
        .as_str()
        .ok_or_else(|| invalid("model configuration has no family"))?
        .to_owned();
    let profile = ["micro", "tiny", "small", "medium", "base"]
        .into_iter()
        .find(|name| ModelConfig::profile_preset(name).as_ref() == Some(&model))
        .unwrap_or("custom")
        .to_owned();
    let record = ModelConfigRecord {
        digest: digest.clone(),
        toml: model.to_toml_string()?,
        config_json,
        parameter_count: count_unique_parameters(&model)?.get(),
        family,
        profile,
    };
    if registry.get_model_config(&digest).await?.is_none()
        && let Err(error) = registry.insert_model_config(&record).await
        && registry.get_model_config(&digest).await?.is_none()
    {
        return Err(error.into());
    }

    let run = RunRecord {
        id: Uuid::now_v7(),
        kind: JobKind::Pretrain,
        stage: JobKind::Pretrain.as_str().into(),
        experiment_id: experiment,
        parent_run_id: None,
        config_digest: digest,
        config_toml,
        dataset_id,
        tokenizer_id,
        base_checkpoint_id: None,
        seed: config.seeds.weights,
        status: JobStatus::Queued,
        created_at: jiff::Timestamp::now(),
        started_at: None,
        finished_at: None,
        attempt_count: 0,
        last_checkpoint_id: None,
        summary_json: None,
        failure_json: None,
        lineage_json: json!({"initialization": "random"}),
    };
    registry.insert_run(&run).await?;
    Ok(run)
}
