//! Grouped on-policy sampling and clipped reference-regularised updates.

mod reward;

pub use reward::{
    InvalidCompletion, RewardComponents, STORY_REWARD_FIXTURE, StoryPrompt, StoryReward,
    story_prompt_fixture,
};

use std::path::Path;
use std::time::Instant;

use burn::module::Module;
use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::{DType, TensorData, activation::log_softmax};
use lillm_core::model::{KvCache, Model};
use lillm_core::units::OptimizerStep;
use lillm_data::dataset::Split;
use lillm_data::tokenizer::{BpeTokenizer, ChatTemplate};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::checkpoint::{Manifest, Stage};
use crate::optim::UpdateStats;

use super::data::{BatchLayout, ResponseBatch, ResponseExample, encode_prompt};
use super::{FullTrainer, PosttrainError, StageOptimisation, positive_f32, read_metrics};

/// Validated bounds for a single-prompt, full categorical rollout group.
/// Sampling uses all vocabulary entries at temperature exactly one.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GrpoConfig {
    /// Number of independent responses to draw (`2..=32`).
    pub group_size: usize,
    /// Sampled token limit per response (`1..=256`), including EOS/SEP.
    pub max_new_tokens: usize,
    /// Maximum optimisation epochs over one frozen group (`1..=8`).
    pub rollout_epochs: usize,
    /// PPO-style ratio clipping radius strictly between 0 and 1.
    pub clip_epsilon: f64,
    /// Nonnegative coefficient on reference KL; zero omits it.
    pub kl_coefficient: f64,
    /// Positive additive constant in group advantage normalization.
    pub advantage_epsilon: f64,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            group_size: 4,
            max_new_tokens: 32,
            rollout_epochs: 1,
            clip_epsilon: 0.2,
            kl_coefficient: 0.01,
            advantage_epsilon: 1e-6,
        }
    }
}

impl GrpoConfig {
    /// Validate the bounded rollout recipe without constructing a decoder.
    pub fn validate(self) -> Result<(), PosttrainError> {
        if !(2..=32).contains(&self.group_size)
            || !(1..=256).contains(&self.max_new_tokens)
            || !(1..=8).contains(&self.rollout_epochs)
            || !((self.clip_epsilon as f32) > 0.0 && (self.clip_epsilon as f32) < 1.0)
            || self.kl_coefficient < 0.0
            || !(self.kl_coefficient as f32).is_finite()
            || !positive_f32(self.advantage_epsilon)
        {
            return Err(PosttrainError::Config(
                "invalid GRPO group, token/epoch bounds or objective coefficients",
            ));
        }
        Ok(())
    }

    /// Validate a fixture prompt and return the exact chat prefix that sampling sees.
    pub fn checked_prefix(
        self,
        tokenizer: &BpeTokenizer,
        prompt: &StoryPrompt,
        context: usize,
    ) -> Result<Vec<u16>, PosttrainError> {
        self.validate()?;
        if prompt.id.trim().is_empty() {
            return Err(PosttrainError::Data("empty GRPO prompt ID"));
        }
        prompt.reward.validate()?;
        let template = ChatTemplate::for_profile(tokenizer.profile());
        let prefix = encode_prompt(tokenizer, template, &prompt.prompt)?;
        if prefix
            .len()
            .checked_add(self.max_new_tokens - 1)
            .is_none_or(|n| n > context || n > i32::MAX as usize)
        {
            return Err(PosttrainError::Data(
                "prompt and maximum rollout length exceed model context",
            ));
        }
        Ok(prefix)
    }
}

/// Why generation ended. Both kinds of explicit terminator are real samples
/// and are kept in every likelihood and gradient calculation.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RolloutStop {
    /// Sampled the tokenizer's EOS.
    Eos,
    /// Sampled the tokenizer's separator/end-of-turn.
    EndOfTurn,
    /// Hit the configured length bound without either terminator.
    Length,
}

/// One generated response, with the old and reference distribution recorded
/// at every sampled action (including EOS or SEP when present).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Completion {
    /// Member index within this rollout group.
    pub index: usize,
    /// Sampled response IDs only, in generation order.
    pub token_ids: Vec<u16>,
    /// Old log probabilities under the actual categorical sampling distribution.
    pub behaviour_logp: Vec<f32>,
    /// Frozen SFT reference log probabilities of the same actions.
    pub reference_logp: Vec<f32>,
    /// Real termination or length cap.
    pub stop: RolloutStop,
    /// Reward component outcomes; total available with `total()`.
    pub reward: RewardComponents,
    /// Group-relative advantage, held fixed throughout all epochs.
    pub advantage: f64,
    /// Mean entropy of the sampling distributions for this completion, in nats.
    pub behaviour_entropy: f64,
}

/// Auditable sample and reduction inputs. Only the live `PendingRollout`
/// can perform updates: these serialisable records cannot be replayed as gradients.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RolloutAudit {
    /// Named sampling recipe. This version is full categorical at temperature 1.
    pub sampling: String,
    /// Seed of the single local ChaCha20 RNG stream for this prompt/group.
    pub seed: u64,
    /// Number of committed GRPO updates before taking the behaviour snapshot.
    pub policy_step: OptimizerStep,
    /// Runtime Loop depth of policy, behaviour and reference.
    pub loop_count: Option<u32>,
    /// Prompt's traceable source ID.
    pub prompt_id: String,
    /// Chat prefix IDs supplied to every member.
    pub prompt_tokens: Vec<u16>,
    /// Recipe used to sample and score the group.
    pub config: GrpoConfig,
    /// Completions in RNG draw order.
    pub completions: Vec<Completion>,
    /// Total number of sampled tokens.
    pub response_tokens: u64,
    /// Average response length, including any sampled terminator.
    pub mean_length: f64,
    /// Mean of the bounded reward over the group.
    pub reward_mean: f64,
    /// Population standard deviation of rewards.
    pub reward_std: f64,
    /// Share of completed responses satisfying every reward term.
    pub success_rate: f64,
    /// Count of rejected completions (bad encoding, text, or repetition).
    pub invalid_completions: usize,
    /// True if the reward advantage is exactly zero for the entire group.
    pub zero_variance: bool,
    /// Wall time for snapshot generation, reward and reference scoring.
    pub rollout_seconds: f64,
}

/// One epoch's pre-update objective statistics.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct GrpoMetrics {
    /// Negative clipped policy objective, averaged across completions.
    pub policy_loss: f64,
    /// Sample reference KL estimator, averaged across completions.
    pub kl: f64,
    /// Policy loss plus configured KL coefficient times KL.
    pub loss: f64,
    /// Mean token ratio to the rollout behaviour, averaged across completions.
    pub mean_ratio: f64,
    /// Fraction of ratios outside `[1-epsilon,1+epsilon]`, same weighting.
    pub clipping_fraction: f64,
    /// Wall time for this epoch, including the optimiser commit if any.
    pub update_seconds: f64,
}

/// One completed GRPO epoch. An all-equal reward group with KL disabled
/// reports no update, rather than stepping AdamW momentum/decay on zero signal.
#[derive(Debug)]
pub struct GrpoStep {
    /// Pre-update objective statistics.
    pub metrics: GrpoMetrics,
    /// Present only if an optimiser update was committed.
    pub update: Option<UpdateStats>,
}

/// GRPO policy with its separate immutable common-SFT reference.
pub struct GrpoTrainer {
    policy: FullTrainer,
    reference: Model,
    config: GrpoConfig,
    completed: OptimizerStep,
}

impl GrpoTrainer {
    /// Initialise policy and reference from the same owned SFT checkpoint.
    pub fn new(
        policy: Model,
        optimisation: StageOptimisation,
        config: GrpoConfig,
    ) -> Result<Self, PosttrainError> {
        config.validate()?;
        let reference = policy.valid();
        Ok(Self {
            policy: FullTrainer::new(policy, optimisation)?,
            reference,
            config,
            completed: OptimizerStep::new(0),
        })
    }

    /// Restore at a completed rollout boundary using the original SFT reference.
    /// No sampled action can be replayed as a gradient from a checkpoint.
    /// The caller verifies the returned manifest's branch, seed and next rollout.
    pub fn restore_native<S: DeserializeOwned>(
        mut self,
        path: &Path,
    ) -> Result<(Self, S, Manifest), PosttrainError> {
        let (policy, state, manifest) =
            FullTrainer::restore_stage(path, self.policy.model, self.policy.config, Stage::Grpo)?;
        self.policy = policy;
        self.completed = manifest.metadata.step;
        Ok((self, state, manifest))
    }

    /// Current policy weights and optimiser state for publication.
    #[must_use]
    pub fn policy(&self) -> &FullTrainer {
        &self.policy
    }

    /// Generate and score a group from the policy at the start of the rollout.
    /// This does not mutate training weights or moments. The returned borrow
    /// prevents training on a different group or replacing the policy mid-group.
    /// The caller should hold its energy permit during this operation.
    pub fn rollout<'a>(
        &'a mut self,
        tokenizer: &BpeTokenizer,
        prompt: &StoryPrompt,
        seed: u64,
    ) -> Result<PendingRollout<'a>, PosttrainError> {
        let start = Instant::now();
        let shape = self.policy.model.config().shape();
        if tokenizer.vocab_size() != shape.vocab_size {
            return Err(PosttrainError::Data(
                "rollout tokenizer differs from the policy vocabulary",
            ));
        }
        let prefix = self
            .config
            .checked_prefix(tokenizer, prompt, shape.context_length)?;
        let layout = BatchLayout {
            pad: tokenizer.pad_id(),
            vocab: shape.vocab_size,
            context: shape.context_length,
        };
        let snapshot = self.policy.model.valid();
        let loops = self.policy.config.loop_count;
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut completions = (0..self.config.group_size)
            .map(|index| {
                sample_completion(
                    &snapshot,
                    tokenizer,
                    &prefix,
                    loops,
                    self.config.max_new_tokens,
                    index,
                    &mut rng,
                    &prompt.reward,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        drop(snapshot);
        let examples = completions
            .iter()
            .map(|sample| {
                ResponseExample::from_tokens(prefix.clone(), &sample.token_ids, layout.context)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let batch = ResponseBatch::new(&examples, layout, &self.policy.model.device())?;
        let reference = action_logp(&self.reference, &batch, loops)?;
        let [b, t] = reference.dims();
        let reference_data = reference.into_data();
        let reference = reference_data
            .as_slice::<f32>()
            .map_err(|_| PosttrainError::Numeric("expected FP32 reference scores"))?;
        if reference.iter().any(|x| !x.is_finite()) {
            return Err(PosttrainError::Numeric("non-finite reference score"));
        }
        let rewards = completions
            .iter()
            .map(|c| c.reward.total())
            .collect::<Vec<_>>();
        let (reward_mean, reward_std, advantages) =
            group_advantages(&rewards, self.config.advantage_epsilon);
        let mut epochs = EpochInputs::new([b, t], &batch, &self.policy.model.device());
        for (c, advantage) in completions.iter_mut().zip(advantages) {
            let len = c.token_ids.len();
            let offset = c.index * t + prefix.len() - 1;
            let positions = offset..offset + len;
            c.reference_logp
                .extend_from_slice(&reference[positions.clone()]);
            c.advantage = advantage;
            epochs.add(positions, c);
        }
        let tensors = epochs.finish();
        let audit = RolloutAudit {
            sampling: "categorical-temperature-1-v1".into(),
            seed,
            policy_step: self.completed,
            loop_count: loops,
            prompt_id: prompt.id.clone(),
            prompt_tokens: prefix,
            config: self.config,
            response_tokens: batch.target_count(),
            mean_length: batch.target_count() as f64 / b as f64,
            reward_mean,
            reward_std,
            success_rate: rewards.iter().filter(|&&r| r == 1.0).count() as f64 / b as f64,
            invalid_completions: completions
                .iter()
                .filter(|c| c.reward.invalid.is_some())
                .count(),
            zero_variance: reward_std == 0.0,
            rollout_seconds: start.elapsed().as_secs_f64(),
            completions,
        };
        Ok(PendingRollout {
            trainer: self,
            audit,
            batch,
            tensors,
            epochs: 0,
            split: prompt.split,
        })
    }
}

/// A frozen rollout together with temporary exclusive access to its policy.
/// The exact group can update the policy only for the configured epoch bound.
pub struct PendingRollout<'a> {
    trainer: &'a mut GrpoTrainer,
    audit: RolloutAudit,
    batch: ResponseBatch,
    tensors: EpochTensors,
    epochs: usize,
    split: Split,
}

impl PendingRollout<'_> {
    /// Immutable rollout data to record with the run. Available before updates.
    #[must_use]
    pub fn audit(&self) -> &RolloutAudit {
        &self.audit
    }

    /// Optimise using this group's immutable behaviour/reference likelihoods.
    /// Held-out groups cannot train. Each successful call commits at most one
    /// AdamW update; earlier epochs remain committed if a later epoch fails.
    pub fn step(&mut self, rate: f64) -> Result<GrpoStep, PosttrainError> {
        if self.split != Split::Train {
            return Err(PosttrainError::Data(
                "held-out rollouts cannot update the policy",
            ));
        }
        if self.epochs >= self.audit.config.rollout_epochs {
            return Err(PosttrainError::Config("rollout epoch bound exhausted"));
        }
        let start = Instant::now();
        let config = self.audit.config;
        let current = action_logp(
            &self.trainer.policy.model,
            &self.batch,
            self.audit.loop_count,
        )?;
        let (mut metrics, sum) =
            self.tensors
                .objective(current, config, self.audit.completions.len())?;
        let update = if self.audit.zero_variance && config.kl_coefficient == 0.0 {
            None
        } else {
            let next_step = self
                .trainer
                .completed
                .get()
                .checked_add(1)
                .ok_or(PosttrainError::Numeric("GRPO step overflow"))?;
            let update =
                self.trainer
                    .policy
                    .step(sum, self.audit.completions.len() as u64, rate)?;
            self.trainer.completed = OptimizerStep::new(next_step);
            Some(update)
        };
        self.epochs += 1;
        metrics.update_seconds = start.elapsed().as_secs_f64();
        Ok(GrpoStep { metrics, update })
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_completion(
    snapshot: &Model,
    tokenizer: &BpeTokenizer,
    prefix: &[u16],
    loops: Option<u32>,
    max: usize,
    index: usize,
    rng: &mut ChaCha20Rng,
    reward: &StoryReward,
) -> Result<Completion, PosttrainError> {
    let device = snapshot.device();
    let vocab = tokenizer.vocab_size();
    let mut cache = KvCache::new(snapshot.config(), 1, loops, DType::F32, &device)?;
    let mut ids = Vec::with_capacity(max);
    let mut behaviour_logp = Vec::with_capacity(max);
    let mut stop = RolloutStop::Length;
    let mut entropy = 0.0;
    for _ in 0..max {
        let unseen = ids.last().map_or(prefix, std::slice::from_ref);
        let start = cache.cache_len();
        let logits = snapshot.forward_step(
            ints(
                unseen.iter().copied().map(i32::from).collect(),
                [1, unseen.len()],
                &device,
            ),
            ints(
                (start..start + unseen.len())
                    .map(|pos| pos as i32)
                    .collect(),
                [1, unseen.len()],
                &device,
            ),
            Tensor::ones([1, start + unseen.len()], &device),
            &mut cache,
            loops,
        )?;
        let last = unseen.len() - 1;
        let row = logits
            .slice([0..1, last..last + 1, 0..vocab])
            .cast(DType::F32)
            .into_data();
        let row = row
            .as_slice::<f32>()
            .map_err(|_| PosttrainError::Numeric("expected FP32 action logits"))?;
        let (token, score, action_entropy) = categorical(row, rng)?;
        ids.push(token);
        behaviour_logp.push(score as f32);
        entropy += action_entropy;
        if token == tokenizer.eos_id() {
            stop = RolloutStop::Eos;
            break;
        }
        if token == tokenizer.sep_id() {
            stop = RolloutStop::EndOfTurn;
            break;
        }
    }
    let content_len = ids.len() - usize::from(stop != RolloutStop::Length);
    let scored = tokenizer.decode(&ids[..content_len], false).map_or_else(
        |_| RewardComponents::invalid(InvalidCompletion::Decode),
        |text| reward.score(&text),
    );
    Ok(Completion {
        index,
        behaviour_entropy: entropy / ids.len() as f64,
        token_ids: ids,
        behaviour_logp,
        reference_logp: Vec::new(),
        stop,
        reward: scored,
        advantage: 0.0,
    })
}

fn ints(values: Vec<i32>, shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// Exact inverse-CDF sampling under `exp(z_i-max(z))/sum_j exp(z_j-max(z))`.
/// The same f64 denominator gives the stored action log probability and
/// `H = log Z - E[z-max(z)]` without allocating a probability vector.
fn categorical(logits: &[f32], rng: &mut ChaCha20Rng) -> Result<(u16, f64, f64), PosttrainError> {
    let mut maximum = f32::NEG_INFINITY;
    for &value in logits {
        if !value.is_finite() {
            return Err(PosttrainError::Numeric("non-finite sampling logits"));
        }
        maximum = maximum.max(value);
    }
    let shifted = |value: f32| f64::from(value) - f64::from(maximum);
    let (mut sum, mut weighted) = (0.0, 0.0);
    for &value in logits {
        let value = shifted(value);
        let weight = value.exp();
        sum += weight;
        weighted += weight * value;
    }
    let log_z = sum.ln();
    let draw = rng.random::<f64>() * sum;
    let mut cumulative = 0.0;
    let mut last_positive = None;
    for (id, &value) in logits.iter().enumerate() {
        let weight = shifted(value).exp();
        if weight > 0.0 {
            last_positive = Some(id);
            cumulative += weight;
            if draw < cumulative {
                break;
            }
        }
    }
    let id = last_positive.ok_or(PosttrainError::Numeric("empty categorical distribution"))?;
    let token = u16::try_from(id)
        .map_err(|_| PosttrainError::Data("categorical vocabulary exceeds u16"))?;
    Ok((
        token,
        shifted(logits[id]) - log_z,
        (log_z - weighted / sum).max(0.0),
    ))
}

/// Population standard deviation, with exact zero for a constant group.
fn group_advantages(rewards: &[f64], epsilon: f64) -> (f64, f64, Vec<f64>) {
    let n = rewards.len();
    let mean = rewards.iter().sum::<f64>() / n as f64;
    if rewards.iter().all(|&r| r == rewards[0]) {
        return (mean, 0.0, vec![0.0; n]);
    }
    let std = (rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    (
        mean,
        std,
        rewards
            .iter()
            .map(|r| (r - mean) / (std + epsilon))
            .collect(),
    )
}

/// Gather the taken actions `[B,T]`; excluded positions have exactly zero logp
/// and gradient. This uses full (untruncated) FP32 log-softmax like the rollout.
fn action_logp(
    model: &Model,
    batch: &ResponseBatch,
    loops: Option<u32>,
) -> Result<Tensor<2>, PosttrainError> {
    let device = model.device();
    let logits = model
        .forward(batch.forward_on(&device, loops))?
        .logits
        .cast(DType::F32);
    let excluded = batch.mask.clone().to_device(&device).bool_not();
    let values = log_softmax(
        logits.mask_fill(excluded.clone().unsqueeze_dim::<3>(2), 0.0),
        2,
    )
    .gather(
        2,
        batch
            .targets
            .clone()
            .to_device(&device)
            .unsqueeze_dim::<3>(2),
    )
    .squeeze_dim::<2>(2);
    Ok(values.mask_fill(excluded, 0.0))
}

struct EpochInputs<'a> {
    shape: [usize; 2],
    device: Device,
    batch: &'a ResponseBatch,
    old: Vec<f32>,
    reference: Vec<f32>,
    weight: Vec<f32>,
    advantage: Vec<f32>,
}

impl<'a> EpochInputs<'a> {
    fn new(shape: [usize; 2], batch: &'a ResponseBatch, device: &Device) -> Self {
        let elements = shape.iter().product();
        Self {
            shape,
            device: device.clone(),
            batch,
            old: vec![0.0; elements],
            reference: vec![0.0; elements],
            weight: vec![0.0; elements],
            advantage: vec![0.0; elements],
        }
    }

    fn add(&mut self, positions: std::ops::Range<usize>, completion: &Completion) {
        self.old[positions.clone()].copy_from_slice(&completion.behaviour_logp);
        self.reference[positions.clone()].copy_from_slice(&completion.reference_logp);
        self.weight[positions.clone()].fill(1.0 / positions.len() as f32);
        self.advantage[positions].fill(completion.advantage as f32);
    }

    fn finish(self) -> EpochTensors {
        let device = &self.device;
        let tensor = |data| Tensor::from_data(TensorData::new(data, self.shape), device);
        EpochTensors {
            old: tensor(self.old),
            reference: tensor(self.reference),
            weight: tensor(self.weight),
            advantage: tensor(self.advantage),
            valid: self.batch.mask.clone(),
        }
    }
}

struct EpochTensors {
    old: Tensor<2>,
    reference: Tensor<2>,
    weight: Tensor<2>,
    advantage: Tensor<2>,
    valid: Tensor<2, Bool>,
}

impl EpochTensors {
    /// DeepSeekMath [R12], equal completion weight within one prompt group:
    /// `mean_i mean_t [-min(rho*A_i, clip(rho)*A_i) + beta*k3(log(ref/pi))]`.
    /// Returns the sum of completion averages; AdamW divides by group size.
    /// The K3 sample is taken under the behaviour distribution, not fresh pi
    /// in later epochs. This is the GRPO regulariser, not an exact categorical KL.
    fn objective(
        &self,
        current: Tensor<2>,
        config: GrpoConfig,
        group: usize,
    ) -> Result<(GrpoMetrics, Tensor<1>), PosttrainError> {
        let log_ratio = current.clone() - self.old.clone();
        let log_reference = self.reference.clone() - current;
        // Odds ratios above e^20 are a failed update, not silently clipped
        // changes to the objective. Negative log ratios may safely underflow exp.
        let invalid = log_ratio
            .clone()
            .is_finite()
            .bool_not()
            .bool_or(log_ratio.clone().greater_elem(20.0))
            .bool_or(log_reference.clone().is_finite().bool_not())
            .bool_or(log_reference.clone().greater_elem(20.0));
        if invalid
            .bool_and(self.valid.clone())
            .any()
            .into_scalar::<bool>()
        {
            return Err(PosttrainError::Numeric(
                "GRPO log ratio is non-finite or exceeds the positive safety bound",
            ));
        }
        let min = 1.0 - config.clip_epsilon;
        let max = 1.0 + config.clip_epsilon;
        let ratio = log_ratio.exp();
        let policy = clipped_policy(ratio.clone(), self.advantage.clone(), min, max);
        let kl = reference_kl(log_reference);
        let clipped = ratio
            .clone()
            .lower_elem(min)
            .bool_or(ratio.clone().greater_elem(max));
        let weighted = |value: Tensor<2>| (value * self.weight.clone()).sum();
        let policy = weighted(policy);
        let kl = weighted(kl);
        let sum = policy.clone() + kl.clone().mul_scalar(config.kl_coefficient);
        let mean = |sum: Tensor<1>| sum.div_scalar(group as f64);
        let [policy_loss, kl, loss, mean_ratio, clipping_fraction] = read_metrics([
            mean(policy),
            mean(kl),
            mean(sum.clone()),
            mean(weighted(ratio)),
            mean(weighted(clipped.float())),
        ])?;
        Ok((
            GrpoMetrics {
                policy_loss,
                kl,
                loss,
                mean_ratio,
                clipping_fraction,
                update_seconds: 0.0,
            },
            sum,
        ))
    }
}

fn clipped_policy(ratio: Tensor<2>, advantage: Tensor<2>, min: f64, max: f64) -> Tensor<2> {
    let clamped = ratio.clone().clamp(min, max) * advantage.clone();
    -(ratio * advantage).min_pair(clamped)
}

/// `exp(x)-1-x` is nonnegative, with a quadratic near equality. Use the
/// fourth-order Taylor series near zero to avoid cancellation in FP32.
fn reference_kl(x: Tensor<2>) -> Tensor<2> {
    let near = x.clone().abs().lower_elem(0.01);
    let y = x.clone().mask_fill(near.clone().bool_not(), 0.0);
    let polynomial =
        y.clone().square() * (y.clone().square().div_scalar(24.0) + y.div_scalar(6.0) + 0.5);
    let direct = (x.clone().exp() - 1.0 - x).clamp_min(0.0);
    direct.mask_where(near, polynomial)
}

#[cfg(test)]
mod tests;
