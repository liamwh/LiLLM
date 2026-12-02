use std::collections::HashSet;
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
use lillm_train::posttrain::data::{BatchLayout, PreferenceBatch, ResponseBatch, ResponseExample};
use lillm_train::posttrain::grpo::{STORY_REWARD_FIXTURE, StoryPrompt, story_prompt_fixture};
use lillm_train::posttrain::{
    DistillConfig, DpoTrainer, GrpoConfig, LoraConfig, StageOptimisation,
};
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dpo: Option<DpoRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grpo: Option<GrpoRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distill: Option<DistillRecipe>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DpoRecipe {
    pub beta: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GrpoRecipe {
    pub seed: u64,
    max_rollouts: Option<NonZeroU64>,
    #[serde(default)]
    pub rollout: GrpoConfig,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DistillRecipe {
    pub teacher_checkpoint_id: Uuid,
    pub temperature: f64,
    pub alpha: f64,
    pub teacher_loop_count: Option<u32>,
}

impl DistillRecipe {
    pub const fn config(self) -> DistillConfig {
        DistillConfig {
            temperature: self.temperature,
            alpha: self.alpha,
            teacher_loop_count: self.teacher_loop_count,
        }
    }
}

const fn constant() -> Schedule {
    Schedule::Constant
}

impl Recipe {
    pub fn parse(text: &str, kind: JobKind, device: DeviceSelection) -> Result<Self> {
        let stage = match kind {
            JobKind::Sft => Stage::Sft,
            JobKind::Lora => Stage::Lora,
            JobKind::Dpo => Stage::Dpo,
            JobKind::Grpo => Stage::Grpo,
            JobKind::Distill => Stage::Distillation,
            _ => return Err(invalid("unsupported CPU post-training method")),
        };
        if device != DeviceSelection::Cpu {
            return Err(invalid("post-training requires the CPU worker"));
        }
        let mut recipe: Self = toml::from_str(text)?;
        if stage == Stage::Lora {
            recipe.lora.get_or_insert_with(LoraConfig::default);
        }
        let groups = [
            recipe.lora.is_some(),
            recipe.dpo.is_some(),
            recipe.grpo.is_some(),
            recipe.distill.is_some(),
        ];
        if recipe.stage() != stage || groups.into_iter().filter(|&present| present).count() > 1 {
            return Err(invalid(
                "post-training recipe must specify only its method's settings",
            ));
        }
        if let Some(adapter) = &recipe.lora {
            let scale = (adapter.alpha / adapter.rank as f64) as f32;
            if adapter.rank == 0 || !scale.is_normal() || scale <= 0.0 || adapter.targets.is_empty()
            {
                return Err(invalid("invalid LoRA rank, alpha or target set"));
            }
        }
        if let Some(dpo) = recipe.dpo {
            DpoTrainer::validate_beta(dpo.beta)?;
        }
        if let Some(grpo) = &mut recipe.grpo {
            grpo.rollout.validate()?;
            let limit = grpo.max_rollouts.get_or_insert(recipe.max_steps);
            limit
                .get()
                .checked_mul(grpo.rollout.group_size as u64)
                .and_then(|n| n.checked_mul(grpo.rollout.max_new_tokens as u64))
                .ok_or_else(|| invalid("GRPO sampled token count would overflow"))?;
        }
        if let Some(distill) = recipe.distill {
            distill.config().validate()?;
        }
        recipe.optimisation.validate()?;
        recipe.schedule.validate()?;
        Ok(recipe)
    }

    pub const fn stage(&self) -> Stage {
        match (
            self.lora.is_some(),
            self.dpo.is_some(),
            self.grpo.is_some(),
            self.distill.is_some(),
        ) {
            (true, _, _, _) => Stage::Lora,
            (_, true, _, _) => Stage::Dpo,
            (_, _, true, _) => Stage::Grpo,
            (_, _, _, true) => Stage::Distillation,
            _ => Stage::Sft,
        }
    }

    pub fn rollout_limit(&self) -> Option<NonZeroU64> {
        self.grpo.and_then(|config| config.max_rollouts)
    }

    pub const fn limit(&self) -> OptimizerStep {
        OptimizerStep::new(self.max_steps.get())
    }

    pub fn check_model(&self, model: &ModelConfig) -> Result<()> {
        check_depth(model, self.optimisation.loop_count)
    }

    pub fn seed(&self, base: u64) -> u64 {
        self.grpo.map_or_else(
            || self.lora.as_ref().map_or(base, |adapter| adapter.seed),
            |grpo| grpo.seed,
        )
    }

    pub fn digest(
        &self,
        source: Uuid,
        base_manifest: Sha256Digest,
        teacher: Option<&impl Serialize>,
        retention: Option<&impl Serialize>,
        data: &Provenance,
    ) -> Result<Sha256Digest> {
        let materialised = if matches!(self.stage(), Stage::Sft | Stage::Lora) {
            serde_json::to_vec(&(
                "lillm.response-sft.cpu.v1",
                self.stage(),
                source,
                base_manifest,
                data,
                self,
            ))?
        } else {
            serde_json::to_vec(&(
                "lillm.post-training.cpu.v1",
                self.stage(),
                source,
                base_manifest,
                teacher,
                retention,
                data,
                self,
            ))?
        };
        Ok(Sha256Digest::of(&materialised))
    }
}

pub(super) fn check_depth(model: &ModelConfig, loops: Option<u32>) -> Result<()> {
    match (model.recurrence(), loops) {
        (None, None) => Ok(()),
        (Some(r), Some(n)) if (1..=r.max_inference_loops).contains(&n) => Ok(()),
        _ => Err(invalid(
            "post-training loop_count must match the model architecture",
        )),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rollout_fixture: Option<RolloutProvenance>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct RolloutProvenance {
    format: String,
    licence: String,
}

pub(super) struct Examples {
    train: SplitExamples,
    validation: SplitExamples,
    test: SplitExamples,
    layout: BatchLayout,
}

struct SplitExamples {
    chosen: Vec<ResponseExample>,
    rejected: Vec<ResponseExample>,
    rollouts: Vec<StoryPrompt>,
    raw_bytes: usize,
}

pub(super) struct Batches {
    pub train: Training,
    pub validation: HeldOutBatch,
    pub test: HeldOutBatch,
}

pub(super) enum Training {
    Responses(Vec<ResponseBatch>),
    Preferences(Vec<PreferenceRow>),
    Rollouts(Vec<StoryPrompt>),
}

pub(super) struct PreferenceRow {
    pub batch: PreferenceBatch,
    pub response_tokens: u64,
}

pub(super) struct HeldOutBatch {
    responses: HeldOutResponses,
    pub rollouts: Vec<StoryPrompt>,
    pub examples: usize,
    pub raw_bytes: usize,
}

enum HeldOutResponses {
    Responses(Box<ResponseBatch>),
    Preferences(Box<PreferenceBatch>),
}

impl HeldOutBatch {
    pub fn response(&self) -> &ResponseBatch {
        match &self.responses {
            HeldOutResponses::Responses(batch) => batch,
            HeldOutResponses::Preferences(batch) => batch.chosen(),
        }
    }

    pub fn preference(&self) -> Result<&PreferenceBatch> {
        match &self.responses {
            HeldOutResponses::Preferences(batch) => Ok(batch),
            HeldOutResponses::Responses(_) => Err(invalid("missing held-out preference pairs")),
        }
    }
}

impl Examples {
    pub fn load(
        tokenizer: &Tokenizer,
        context: usize,
        recipe: &Recipe,
    ) -> Result<(Self, Provenance)> {
        let layout = BatchLayout {
            pad: tokenizer.model.pad_id(),
            vocab: tokenizer.model.vocab_size(),
            context,
        };
        let fixture = PostTrainingFixture::load()?;
        let fixture_digest = fixture.digest().parse::<Sha256Digest>()?;
        let template = ChatTemplate::for_profile(tokenizer.model.profile());
        let mut prompt_ids = HashSet::new();
        let mut prompt_prefixes = HashSet::new();
        let mut load_split = |split| -> Result<_> {
            let mut rows = SplitExamples {
                chosen: Vec::new(),
                rejected: Vec::new(),
                rollouts: Vec::new(),
                raw_bytes: 0,
            };
            let chosen_identity = if split == Split::Train && recipe.grpo.is_some() {
                None
            } else {
                let mut ids = Vec::new();
                for item in fixture.examples(split) {
                    let encode = |response: &str| {
                        ResponseExample::from_chat(
                            &tokenizer.model,
                            template,
                            &item.prompt,
                            response,
                            context,
                        )
                    };
                    let chosen = encode(&item.chosen)?;
                    if recipe.dpo.is_some() {
                        let rejected = encode(&item.rejected)?;
                        if rejected == chosen {
                            return Err(invalid("preference responses encode to the same tokens"));
                        }
                        rows.rejected.push(rejected);
                    }
                    rows.chosen.push(chosen);
                    rows.raw_bytes += item.chosen.len();
                    ids.push(item.id.as_str());
                }
                // Preserve the established SFT identity. DPO additionally binds
                // the rejected sequences and their distinct response masks.
                let material = (fixture_digest, split, template, ids, encoded(&rows.chosen));
                let bytes = if recipe.dpo.is_some() {
                    serde_json::to_vec(&(material, encoded(&rows.rejected)))?
                } else {
                    serde_json::to_vec(&material)?
                };
                Some(Sha256Digest::of(&bytes))
            };
            let digest = if let Some(grpo) = recipe.grpo {
                rows.rollouts = story_prompt_fixture(split);
                let mut prefixes = Vec::with_capacity(rows.rollouts.len());
                for row in &rows.rollouts {
                    let prefix = grpo
                        .rollout
                        .checked_prefix(&tokenizer.model, row, context)?;
                    if row.split != split
                        || !prompt_ids.insert(row.id.clone())
                        || !prompt_prefixes.insert(prefix.clone())
                    {
                        return Err(invalid(
                            "GRPO fixtures must have disjoint prompt IDs and prefixes",
                        ));
                    }
                    prefixes.push(prefix);
                }
                Sha256Digest::of(&serde_json::to_vec(&(
                    STORY_REWARD_FIXTURE,
                    split,
                    template,
                    &rows.rollouts,
                    prefixes,
                    chosen_identity,
                ))?)
            } else {
                chosen_identity.ok_or_else(|| invalid("missing supervised fixture split"))?
            };
            Ok((
                rows,
                DataIdentity {
                    dataset: digest,
                    tokenizer: tokenizer.digest,
                },
            ))
        };
        let (train, train_identity) = load_split(Split::Train)?;
        let (validation, validation_identity) = load_split(Split::Validation)?;
        let (test, test_identity) = load_split(Split::Test)?;
        let provenance = Provenance {
            fixture: POSTTRAIN_FORMAT.into(),
            licence: fixture.licence,
            fixture_digest,
            template,
            train: train_identity,
            validation: validation_identity,
            test: test_identity,
            rollout_fixture: recipe.grpo.map(|_| RolloutProvenance {
                format: STORY_REWARD_FIXTURE.into(),
                licence: "CC0-1.0".into(),
            }),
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

    pub fn batches(self, device: &Device) -> Result<Batches> {
        let layout = self.layout;
        let response = |rows: &[ResponseExample]| ResponseBatch::new(rows, layout, device);
        let preference = |chosen: &[ResponseExample], rejected: &[ResponseExample]| {
            PreferenceBatch::new(chosen, rejected, layout, device)
        };
        let train = if !self.train.rollouts.is_empty() {
            Training::Rollouts(self.train.rollouts)
        } else if self.train.rejected.is_empty() {
            Training::Responses(
                self.train
                    .chosen
                    .iter()
                    .map(|row| response(std::slice::from_ref(row)))
                    .collect::<std::result::Result<_, _>>()?,
            )
        } else {
            Training::Preferences(
                self.train
                    .chosen
                    .iter()
                    .zip(&self.train.rejected)
                    .map(|(chosen, rejected)| {
                        let batch = preference(
                            std::slice::from_ref(chosen),
                            std::slice::from_ref(rejected),
                        )?;
                        let response_tokens = (chosen.tokens().len() - chosen.response_start()
                            + rejected.tokens().len()
                            - rejected.response_start())
                            as u64;
                        Ok(PreferenceRow {
                            batch,
                            response_tokens,
                        })
                    })
                    .collect::<std::result::Result<_, lillm_train::posttrain::PosttrainError>>()?,
            )
        };
        // A missing split is a fixture error, never a modulo-zero cursor.
        if train.len() == 0 {
            return Err(invalid("empty post-training fixture split"));
        }
        let held = |rows: SplitExamples| -> Result<_> {
            let responses = if rows.rejected.is_empty() {
                HeldOutResponses::Responses(Box::new(response(&rows.chosen)?))
            } else {
                HeldOutResponses::Preferences(Box::new(preference(&rows.chosen, &rows.rejected)?))
            };
            Ok(HeldOutBatch {
                responses,
                rollouts: rows.rollouts,
                examples: rows.chosen.len(),
                raw_bytes: rows.raw_bytes,
            })
        };
        Ok(Batches {
            train,
            validation: held(self.validation)?,
            test: held(self.test)?,
        })
    }
}

fn encoded(rows: &[ResponseExample]) -> Vec<(&[u16], usize)> {
    rows.iter()
        .map(|row| (row.tokens(), row.response_start()))
        .collect()
}

impl Training {
    fn len(&self) -> usize {
        match self {
            Self::Responses(rows) => rows.len(),
            Self::Preferences(rows) => rows.len(),
            Self::Rollouts(rows) => rows.len(),
        }
    }

    pub fn cursor(&self, completed: u64) -> usize {
        (completed % self.len() as u64) as usize
    }

    pub fn target_count(&self, step: OptimizerStep) -> Result<Option<u64>> {
        fn count<T>(rows: &[T], step: u64, tokens: impl Fn(&T) -> u64) -> Result<u64> {
            let (epochs, tail) = (step / rows.len() as u64, step % rows.len() as u64);
            let per_epoch = rows.iter().map(&tokens).sum::<u64>();
            epochs
                .checked_mul(per_epoch)
                .and_then(|n| n.checked_add(rows[..tail as usize].iter().map(tokens).sum()))
                .ok_or_else(|| invalid("post-training response token count would overflow"))
        }
        match self {
            Self::Responses(rows) => count(rows, step.get(), ResponseBatch::target_count).map(Some),
            Self::Preferences(rows) => count(rows, step.get(), |row| row.response_tokens).map(Some),
            Self::Rollouts(_) => Ok(None),
        }
    }
}
