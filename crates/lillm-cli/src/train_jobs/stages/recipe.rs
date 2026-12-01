use std::num::NonZeroU64;

use burn::prelude::Device;
use lillm_core::config::ModelConfig;
use lillm_core::units::OptimizerStep;
use lillm_data::dataset::Split;
use lillm_data::fixtures::{POSTTRAIN_FORMAT, PostTrainingFixture};
use lillm_data::tokenizer::ChatTemplate;
use lillm_registry::JobKind;
use lillm_registry::specs::DeviceSelection;
use lillm_train::checkpoint::Stage;
use lillm_train::config::{DataIdentity, Sha256Digest};
use lillm_train::posttrain::data::{BatchLayout, ResponseBatch, ResponseExample};
use lillm_train::posttrain::{LoraConfig, StageOptimisation};
use lillm_train::scheduler::Schedule;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::super::inputs::Tokenizer;
use super::super::{Result, invalid};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Recipe {
    max_steps: NonZeroU64,
    pub checkpoint_every: Option<NonZeroU64>,
    #[serde(default)]
    pub optimisation: StageOptimisation,
    #[serde(default = "constant")]
    pub schedule: Schedule,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraConfig>,
}

const fn constant() -> Schedule {
    Schedule::Constant
}

impl Recipe {
    pub fn parse(text: &str, kind: JobKind, device: DeviceSelection) -> Result<Self> {
        if !matches!(kind, JobKind::Sft | JobKind::Lora) {
            return Err(invalid(format!(
                "{} has no post-training worker implementation",
                kind.as_str()
            )));
        }
        if device != DeviceSelection::Cpu {
            return Err(invalid("SFT and LoRA require the CPU worker"));
        }
        let mut recipe: Self = toml::from_str(text)?;
        if kind == JobKind::Lora {
            let adapter = recipe.lora.get_or_insert_with(LoraConfig::default);
            let scale = (adapter.alpha / adapter.rank as f64) as f32;
            if adapter.rank == 0 || !scale.is_normal() || scale <= 0.0 || adapter.targets.is_empty()
            {
                return Err(invalid("invalid LoRA rank, alpha or target set"));
            }
        } else if recipe.lora.is_some() {
            return Err(invalid("full SFT does not accept a LoRA adapter recipe"));
        }
        recipe.optimisation.validate()?;
        recipe.schedule.validate()?;
        Ok(recipe)
    }

    pub const fn stage(&self) -> Stage {
        if self.lora.is_some() {
            Stage::Lora
        } else {
            Stage::Sft
        }
    }

    pub const fn limit(&self) -> OptimizerStep {
        OptimizerStep::new(self.max_steps.get())
    }

    pub fn check_model(&self, model: &ModelConfig) -> Result<()> {
        match (model.recurrence(), self.optimisation.loop_count) {
            (None, None) => Ok(()),
            (Some(r), Some(n)) if (1..=r.max_inference_loops).contains(&n) => Ok(()),
            _ => Err(invalid(
                "post-training loop_count must match the source architecture",
            )),
        }
    }

    pub fn seed(&self, base: u64) -> u64 {
        self.lora.as_ref().map_or(base, |adapter| adapter.seed)
    }

    pub fn digest(
        &self,
        source: Uuid,
        base_manifest: Sha256Digest,
        data: &Provenance,
    ) -> Result<Sha256Digest> {
        let materialised = (
            "lillm.response-sft.cpu.v1",
            self.stage(),
            source,
            base_manifest,
            data,
            self,
        );
        Ok(Sha256Digest::of(&serde_json::to_vec(&materialised)?))
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Provenance {
    pub fixture: String,
    pub licence: String,
    pub fixture_digest: Sha256Digest,
    pub template: ChatTemplate,
    pub train: DataIdentity,
    pub validation: DataIdentity,
    pub test: DataIdentity,
}

pub(super) struct Examples {
    train: Vec<ResponseExample>,
    validation: Vec<ResponseExample>,
    test: Vec<ResponseExample>,
    layout: BatchLayout,
}

pub(super) struct Batches {
    pub train: Vec<ResponseBatch>,
    pub validation: ResponseBatch,
    pub test: ResponseBatch,
    pub validation_examples: usize,
    pub test_examples: usize,
}

impl Examples {
    pub fn load(tokenizer: &Tokenizer, model: &ModelConfig) -> Result<(Self, Provenance)> {
        let layout = BatchLayout {
            pad: tokenizer.model.pad_id(),
            vocab: tokenizer.model.vocab_size(),
            context: model.shape().context_length,
        };
        let fixture = PostTrainingFixture::load()?;
        let fixture_digest = fixture.digest().parse::<Sha256Digest>()?;
        let template = ChatTemplate::for_profile(tokenizer.model.profile());
        let split = |split| -> Result<_> {
            let mut rows = Vec::new();
            let mut ids = Vec::new();
            for item in fixture.examples(split) {
                rows.push(ResponseExample::from_chat(
                    &tokenizer.model,
                    template,
                    &item.prompt,
                    &item.chosen,
                    layout.context,
                )?);
                ids.push(item.id.as_str());
            }
            // Bind source bytes, split identity, row order and the actual
            // token sequence/shifted response boundary, not just row counts.
            let encoded = rows
                .iter()
                .map(|row| (row.tokens(), row.response_start()))
                .collect::<Vec<_>>();
            let digest = Sha256Digest::of(&serde_json::to_vec(&(
                fixture_digest,
                split,
                template,
                ids,
                encoded,
            ))?);
            Ok((
                rows,
                DataIdentity {
                    dataset: digest,
                    tokenizer: tokenizer.digest,
                },
            ))
        };
        let (train, train_identity) = split(Split::Train)?;
        let (validation, validation_identity) = split(Split::Validation)?;
        let (test, test_identity) = split(Split::Test)?;
        let provenance = Provenance {
            fixture: POSTTRAIN_FORMAT.into(),
            licence: fixture.licence,
            fixture_digest,
            template,
            train: train_identity,
            validation: validation_identity,
            test: test_identity,
        };
        Ok((
            Self {
                train,
                validation,
                test,
                layout,
            },
            provenance,
        ))
    }

    pub fn batches(&self, device: &Device) -> Result<Batches> {
        let train = self
            .train
            .iter()
            .map(|example| ResponseBatch::new(std::slice::from_ref(example), self.layout, device))
            .collect::<std::result::Result<_, _>>()?;
        Ok(Batches {
            train,
            validation: ResponseBatch::new(&self.validation, self.layout, device)?,
            test: ResponseBatch::new(&self.test, self.layout, device)?,
            validation_examples: self.validation.len(),
            test_examples: self.test.len(),
        })
    }
}

impl Batches {
    pub fn cursor(&self, step: OptimizerStep) -> usize {
        (step.get() % self.train.len() as u64) as usize
    }

    pub fn target_count(&self, step: OptimizerStep) -> Result<u64> {
        let epochs = step.get() / self.train.len() as u64;
        let tail = self.cursor(step);
        let tokens =
            |rows: &[ResponseBatch]| rows.iter().map(ResponseBatch::target_count).sum::<u64>();
        epochs
            .checked_mul(tokens(&self.train))
            .and_then(|n| n.checked_add(tokens(&self.train[..tail])))
            .ok_or_else(|| invalid("post-training response token count would overflow"))
    }
}
