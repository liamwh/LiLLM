use std::path::Path;

use jiff::Timestamp;
use lillm_core::registry::count_unique_parameters;
use lillm_data::dataset::Split;
use lillm_registry::specs::DeviceSelection;
use lillm_registry::{JobKind, JobStatus, Registry, RunRecord};
use lillm_train::checkpoint::{self, Manifest, Parent, Stage};
use lillm_train::config::{DataIdentity, Sha256Digest};
use lillm_train::pretrain::StopReason;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::super::inputs::{self, Prepared, RegisteredCheckpoint, Tokenizer};
use super::super::{Result, invalid};
use super::recipe::{Examples, Provenance, Recipe, check_depth};

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Branch {
    pub parent: Parent,
    pub base_manifest: Sha256Digest,
    pub recipe_digest: Sha256Digest,
    pub data: Provenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher: Option<Teacher>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<Retention>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Teacher {
    pub parent: Parent,
    pub manifest: Sha256Digest,
    pub parameters: u64,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Retention {
    pub validation: DataIdentity,
    pub test: DataIdentity,
}

pub(super) struct Source {
    pub checkpoint: RegisteredCheckpoint,
    pub run: RunRecord,
}

impl Source {
    async fn lookup(home: &Path, registry: &Registry<'_>, checkpoint_id: Uuid) -> Result<Self> {
        let checkpoint = RegisteredCheckpoint::lookup(home, registry, checkpoint_id).await?;
        let run = inputs::get_run(registry, checkpoint.record.run_id).await?;
        Ok(Self { checkpoint, run })
    }

    fn parent(&self) -> Parent {
        Parent {
            run_id: self.run.id,
            checkpoint_id: self.checkpoint.record.id,
        }
    }

    fn digest(&self) -> Result<Sha256Digest> {
        Ok(self.checkpoint.record.path_digest.parse()?)
    }

    fn verify(&self, manifest: &Manifest, tokenizer: &Tokenizer) -> Result<()> {
        self.checkpoint.check(manifest)?;
        let meta = &manifest.metadata;
        if self.run.kind != kind(meta.stage)
            || manifest.architecture_digest != self.run.config_digest
            || meta.stage == Stage::Lora
        {
            return Err(invalid(
                "source must be a full native decoder matching its registered stage and architecture",
            ));
        }
        tokenizer.check(&meta.model, meta.data.tokenizer)?;
        if meta.stage != Stage::Pretrain {
            let branch = Branch::deserialize(&self.run.lineage_json)?;
            if self.run.base_checkpoint_id != Some(branch.parent.checkpoint_id)
                || self.run.parent_run_id != Some(branch.parent.run_id)
                || meta.lineage.parent != Some(branch.parent)
                || meta.recipe_digest != branch.recipe_digest
                || meta.data != branch.data.train
            {
                return Err(invalid(
                    "source checkpoint does not match the registered post-training branch",
                ));
            }
        }
        Ok(())
    }
}

pub(super) const fn kind(stage: Stage) -> JobKind {
    match stage {
        Stage::Pretrain => JobKind::Pretrain,
        Stage::Sft => JobKind::Sft,
        Stage::Lora => JobKind::Lora,
        Stage::Dpo => JobKind::Dpo,
        Stage::Grpo => JobKind::Grpo,
        Stage::Distillation => JobKind::Distill,
    }
}

enum Data {
    Tokenizer(Box<Tokenizer>),
    Retention(Box<Prepared>),
}

pub(super) struct Sources {
    pub base: Source,
    pub teacher: Option<Source>,
    data: Data,
}

impl Sources {
    pub async fn lookup(
        home: &Path,
        registry: &Registry<'_>,
        checkpoint_id: Uuid,
        recipe: &Recipe,
    ) -> Result<Self> {
        let base = Source::lookup(home, registry, checkpoint_id).await?;
        let teacher = if let Some(distill) = recipe.distill {
            let teacher = Source::lookup(home, registry, distill.teacher_checkpoint_id).await?;
            if teacher.run.tokenizer_id != base.run.tokenizer_id {
                return Err(invalid(
                    "teacher and student must use the same registered tokenizer",
                ));
            }
            Some(teacher)
        } else {
            None
        };
        let data = match recipe.stage() {
            Stage::Dpo | Stage::Grpo => {
                if base.run.kind != JobKind::Sft {
                    return Err(invalid(
                        "DPO and GRPO require a completed full SFT checkpoint",
                    ));
                }
                Data::Retention(Box::new(
                    Prepared::open(home, registry, base.run.dataset_id, base.run.tokenizer_id)
                        .await?,
                ))
            }
            _ => Data::Tokenizer(Box::new(
                Tokenizer::load(home, registry, base.run.tokenizer_id).await?,
            )),
        };
        Ok(Self {
            base,
            teacher,
            data,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        match &self.data {
            Data::Tokenizer(tokenizer) => tokenizer,
            Data::Retention(prepared) => &prepared.tokenizer,
        }
    }

    pub fn prepared(&self) -> Option<&Prepared> {
        match &self.data {
            Data::Tokenizer(_) => None,
            Data::Retention(prepared) => Some(prepared),
        }
    }

    pub fn bind(
        &self,
        manifest: &Manifest,
        teacher_manifest: Option<&Manifest>,
        recipe: &Recipe,
    ) -> Result<(Branch, Examples)> {
        let tokenizer = self.tokenizer();
        self.base.verify(manifest, tokenizer)?;
        let model = &manifest.metadata.model;
        recipe.check_model(model)?;
        let mut context = model.shape().context_length;
        match recipe.stage() {
            Stage::Sft | Stage::Lora if manifest.metadata.stage != Stage::Pretrain => {
                return Err(invalid(
                    "SFT and LoRA require a verified pretraining checkpoint",
                ));
            }
            Stage::Dpo | Stage::Grpo
                if manifest.metadata.stage != Stage::Sft
                    || manifest.metadata.step.get() == 0
                    || !matches!(
                        manifest.metadata.kind,
                        checkpoint::CheckpointKind::Terminal {
                            reason: StopReason::StepLimit
                        }
                    ) =>
            {
                return Err(invalid(
                    "DPO and GRPO require a completed full SFT checkpoint",
                ));
            }
            _ => {}
        }
        let teacher = if let Some(distill) = recipe.distill {
            let (source, meta) = self
                .teacher
                .as_ref()
                .zip(teacher_manifest)
                .ok_or_else(|| invalid("distillation teacher checkpoint is missing"))?;
            source.verify(meta, tokenizer)?;
            let teacher = &meta.metadata.model;
            check_depth(teacher, distill.teacher_loop_count)?;
            let parameters = count_unique_parameters(teacher)?.get();
            if meta.metadata.step.get() == 0 || parameters <= count_unique_parameters(model)?.get()
            {
                return Err(invalid(
                    "distillation requires a trained teacher with more parameters than the student",
                ));
            }
            context = context.min(teacher.shape().context_length);
            Some(Teacher {
                parent: source.parent(),
                manifest: source.digest()?,
                parameters,
            })
        } else {
            None
        };
        let retention = self
            .prepared()
            .map(|prepared| -> Result<_> {
                if prepared.sequence_len() as usize != model.shape().context_length {
                    return Err(invalid(
                        "base retention requires the common SFT model's original corpus context",
                    ));
                }
                Ok(Retention {
                    validation: prepared.identity(Split::Validation)?,
                    test: prepared.identity(Split::Test)?,
                })
            })
            .transpose()?;
        let (examples, data) = Examples::load(tokenizer, context, recipe)?;
        let base_manifest = self.base.digest()?;
        let parent = self.base.parent();
        let recipe_digest = recipe.digest(
            parent.checkpoint_id,
            base_manifest,
            teacher.as_ref(),
            retention.as_ref(),
            &data,
        )?;
        Ok((
            Branch {
                parent,
                base_manifest,
                recipe_digest,
                data,
                teacher,
                retention,
            },
            examples,
        ))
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
    let sources = Sources::lookup(home, registry, checkpoint_id, &recipe).await?;
    let manifest = checkpoint::verify(&sources.base.checkpoint.path)?;
    let teacher_manifest = sources
        .teacher
        .as_ref()
        .map(|teacher| checkpoint::verify(&teacher.checkpoint.path))
        .transpose()?;
    let (branch, _) = sources.bind(&manifest, teacher_manifest.as_ref(), &recipe)?;
    let source = &sources.base;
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
