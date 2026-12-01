use std::path::Path;

use jiff::Timestamp;
use lillm_registry::specs::DeviceSelection;
use lillm_registry::{JobKind, JobStatus, Registry, RunRecord};
use lillm_train::checkpoint::{self, Manifest, Parent, Stage};
use lillm_train::config::Sha256Digest;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::super::inputs::{self, RegisteredCheckpoint, Tokenizer};
use super::super::{Result, invalid};
use super::recipe::{Examples, Provenance, Recipe};

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Branch {
    pub parent: Parent,
    pub base_manifest: Sha256Digest,
    pub recipe_digest: Sha256Digest,
    pub data: Provenance,
}

pub(super) struct Source {
    pub checkpoint: RegisteredCheckpoint,
    pub run: RunRecord,
    pub tokenizer: Tokenizer,
}

impl Source {
    pub async fn lookup(home: &Path, registry: &Registry<'_>, checkpoint_id: Uuid) -> Result<Self> {
        let checkpoint = RegisteredCheckpoint::lookup(home, registry, checkpoint_id).await?;
        let run = inputs::get_run(registry, checkpoint.record.run_id).await?;
        if run.kind != JobKind::Pretrain {
            return Err(invalid(
                "SFT and LoRA branch directly from a verified pretraining checkpoint",
            ));
        }
        let tokenizer = Tokenizer::load(home, registry, run.tokenizer_id).await?;
        Ok(Self {
            checkpoint,
            run,
            tokenizer,
        })
    }

    pub fn bind(&self, manifest: &Manifest, recipe: &Recipe) -> Result<(Branch, Examples)> {
        self.checkpoint.check(manifest)?;
        if manifest.metadata.stage != Stage::Pretrain
            || manifest.architecture_digest != self.run.config_digest
        {
            return Err(invalid(
                "native pretraining source disagrees with its registered architecture or stage",
            ));
        }
        let model = &manifest.metadata.model;
        self.tokenizer
            .check(model, manifest.metadata.data.tokenizer)?;
        recipe.check_model(model)?;
        let (examples, data) = Examples::load(&self.tokenizer, model)?;
        let base_manifest = self.checkpoint.record.path_digest.parse()?;
        let parent = Parent {
            run_id: self.run.id,
            checkpoint_id: self.checkpoint.record.id,
        };
        let branch = Branch {
            parent,
            base_manifest,
            recipe_digest: recipe.digest(parent.checkpoint_id, base_manifest, &data)?,
            data,
        };
        Ok((branch, examples))
    }
}

/// Register a CPU post-training branch without enqueuing a job or training.
pub(crate) async fn create_stage_run(
    home: &Path,
    registry: &Registry<'_>,
    kind: JobKind,
    config_toml: String,
    checkpoint_id: Uuid,
) -> Result<RunRecord> {
    let recipe = Recipe::parse(&config_toml, kind, DeviceSelection::Cpu)?;
    let source = Source::lookup(home, registry, checkpoint_id).await?;
    let manifest = checkpoint::verify(&source.checkpoint.path)?;
    let (branch, _) = source.bind(&manifest, &recipe)?;
    let run = RunRecord {
        id: Uuid::now_v7(),
        kind,
        stage: kind.as_str().into(),
        experiment_id: None,
        parent_run_id: Some(branch.parent.run_id),
        config_digest: manifest.architecture_digest,
        config_toml,
        // Preserve the decoder's upstream corpus and tokenizer for export and
        // generic inference. The stage data is bound separately in lineage.
        dataset_id: source.run.dataset_id,
        tokenizer_id: source.run.tokenizer_id,
        base_checkpoint_id: Some(branch.parent.checkpoint_id),
        seed: recipe.seed(source.run.seed),
        status: JobStatus::Queued,
        created_at: Timestamp::now(),
        started_at: None,
        finished_at: None,
        attempt_count: 0,
        last_checkpoint_id: None,
        summary_json: None,
        failure_json: None,
        lineage_json: serde_json::to_value(branch)?,
    };
    registry.insert_run(&run).await?;
    Ok(run)
}
