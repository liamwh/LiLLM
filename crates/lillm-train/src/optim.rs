//! FP32 grouped optimisers with transactional updates and Burnpack state.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::{Device, Tensor};
use burn::tensor::{DType, TensorData};
use burn_pack::{Reader, Scalar, Writer};
use lillm_core::model::Model;
use lillm_core::registry::{ParamKind, parameter_layout};
use lillm_core::units::OptimizerStep;
use serde::{Deserialize, Serialize};

use crate::stability::{self, GradientStats};

/// Group rate and shrinkage at peak LR. Weight decay is fixed at `peak_decay / peak_lr`.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rate {
    /// Learning rate at schedule multiplier one.
    pub peak_lr: f64,
    /// Decoupled shrinkage product `lr * weight_decay` at peak.
    pub peak_decay: f64,
}

impl Rate {
    fn validate(self) -> Result<(), OptimError> {
        if !self.peak_lr.is_finite()
            || !(self.peak_lr as f32).is_finite()
            || self.peak_lr as f32 <= 0.0
            || !(0.0..1.0).contains(&self.peak_decay)
            || !self.weight_decay().is_finite()
        {
            return Err(OptimError::Config(
                "invalid peak learning rate or decay product",
            ));
        }
        Ok(())
    }

    /// Fixed weight-decay coefficient. Validate the recipe first.
    pub fn weight_decay(self) -> f64 {
        self.peak_decay / self.peak_lr
    }
}

/// AdamW with epsilon outside the square root and state in FP32.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdamW {
    /// Rate and decoupled weight decay.
    pub rate: Rate,
    /// First-moment exponential coefficient.
    pub beta1: f64,
    /// Second-moment exponential coefficient.
    pub beta2: f64,
    /// A positive normal FP32 epsilon.
    pub epsilon: f64,
}

impl AdamW {
    fn validate(self) -> Result<(), OptimError> {
        self.rate.validate()?;
        if !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
            || !positive_normal(self.epsilon)
        {
            return Err(OptimError::Config("invalid AdamW beta or epsilon"));
        }
        Ok(())
    }
}

impl Default for AdamW {
    fn default() -> Self {
        Self {
            rate: Rate {
                peak_lr: 0.001,
                peak_decay: 0.0,
            },
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
        }
    }
}

/// Scaling assumes the project's persisted matrix convention `[out, in]`.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MuonScaling {
    /// Original-oriented scaling `sqrt(max(1, out / in))`.
    Standard,
    /// Scalable Muon [R02] RMS matching `0.2 * sqrt(max(out, in))`.
    RmsMatched,
}

/// Versioned Newton–Schulz recipe. The two scaling variants share this polynomial.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Orthogonalization {
    /// Quintic with coefficients `(3.4445, -4.7750, 2.0315)` [R33].
    QuinticV1,
}

/// Muon with FP32 momentum and a smaller-side Gram matrix.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Muon {
    /// Rate and decoupled weight decay.
    pub rate: Rate,
    /// Momentum `mu` in `M = mu * M + g`.
    pub momentum: f64,
    /// Use `g + mu * M`; otherwise orthogonalise `M` directly.
    pub nesterov: bool,
    /// Lower bound on the Frobenius normaliser.
    pub epsilon: f64,
    /// Number of quintic iterations, in `1..=16`.
    pub iterations: u8,
    /// Polynomial recipe.
    pub orthogonalization: Orthogonalization,
    /// Scaling applied after restoring the storage orientation.
    pub scaling: MuonScaling,
}

impl Muon {
    fn validate(self) -> Result<(), OptimError> {
        self.rate.validate()?;
        if !(0.0..1.0).contains(&self.momentum)
            || !positive_normal(self.epsilon)
            || !(1..=16).contains(&self.iterations)
        {
            return Err(OptimError::Config(
                "invalid Muon momentum, epsilon or iteration count",
            ));
        }
        Ok(())
    }
}

impl Default for Muon {
    fn default() -> Self {
        Self {
            rate: Rate {
                peak_lr: 0.02,
                peak_decay: 0.0,
            },
            momentum: 0.95,
            nesterov: true,
            epsilon: 1e-7,
            iterations: 5,
            orthogonalization: Orthogonalization::QuinticV1,
            scaling: MuonScaling::Standard,
        }
    }
}

fn positive_normal(x: f64) -> bool {
    let x = x as f32;
    x.is_normal() && x > 0.0
}

/// Algorithm for hidden attention and MLP projections only.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "algorithm", rename_all = "snake_case")]
pub enum MatrixOptimizer {
    /// AdamW-only baseline.
    AdamW(AdamW),
    /// Hybrid Muon and AdamW.
    Muon(Muon),
}

/// Explicit optimiser roles, independent of tensor rank.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Group {
    /// Attention and MLP projection matrices.
    Matrix,
    /// Token embedding and untied output, or the single tied tensor.
    Embedding,
    /// Hashed memory lookup tables; inherit the embedding rate but never decay.
    NgramTable,
    /// Norm gains, low-rank GatedNorm projections, bias and scalar parameters.
    Scale,
    /// Explicit post-training adapter parameters, always AdamW.
    Adapter,
    /// Frozen parameters are excluded from updates and state.
    Frozen,
}

/// Group-specific hyperparameters. Default uses pure AdamW, with no decay.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerConfig {
    /// Hidden matrix algorithm and hyperparameters.
    pub matrix: MatrixOptimizer,
    /// Embedding and output head hyperparameters.
    pub embedding: AdamW,
    /// Norm, gate, bias and scalar hyperparameters.
    pub scale: AdamW,
    /// Adapter hyperparameters.
    pub adapter: AdamW,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            matrix: MatrixOptimizer::AdamW(AdamW::default()),
            embedding: AdamW::default(),
            scale: AdamW::default(),
            adapter: AdamW::default(),
        }
    }
}

impl OptimizerConfig {
    /// Check all group hyperparameters, even for an unused group.
    pub fn validate(self) -> Result<(), OptimError> {
        match self.matrix {
            MatrixOptimizer::AdamW(cfg) => cfg.validate()?,
            MatrixOptimizer::Muon(cfg) => cfg.validate()?,
        }
        self.embedding.validate()?;
        self.scale.validate()?;
        self.adapter.validate()
    }

    fn algorithm(self, group: Group) -> Option<MatrixOptimizer> {
        match group {
            Group::Matrix => Some(self.matrix),
            Group::Embedding => Some(MatrixOptimizer::AdamW(self.embedding)),
            Group::NgramTable => {
                let mut table = self.embedding;
                table.rate.peak_decay = 0.0;
                Some(MatrixOptimizer::AdamW(table))
            }
            Group::Scale => Some(MatrixOptimizer::AdamW(self.scale)),
            Group::Adapter => Some(MatrixOptimizer::AdamW(self.adapter)),
            Group::Frozen => None,
        }
    }
}

impl MatrixOptimizer {
    fn rate(self) -> Rate {
        match self {
            Self::AdamW(cfg) => cfg.rate,
            Self::Muon(cfg) => cfg.rate,
        }
    }
}

/// An assignment references one unique live parameter by its Burn module path.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Assignment {
    /// Dot-separated module path.
    pub name: String,
    /// Alternate names that have no separate parameter or state.
    pub aliases: Vec<String>,
    /// The one role used for this parameter.
    pub group: Group,
}

/// Stable parameter assignment and checked native identity saved in a checkpoint.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Membership {
    /// Assignment independent of traversal order.
    pub assignment: Assignment,
    /// Stable Burnpack parameter ID.
    pub id: u64,
    /// Storage shape. The master dtype is FP32 for every entry.
    pub shape: Vec<usize>,
}

/// Actual learning rate and decoupled shrinkage for a group updated this step.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct GroupRate {
    /// Group's configured peak values.
    pub peak: Rate,
    /// Learning rate after schedule scaling.
    pub lr: f64,
    /// Fixed weight decay coefficient.
    pub weight_decay: f64,
    /// `delta = lr * weight_decay` for this update.
    pub delta: f64,
    /// Number of unique parameters that received this update.
    pub updated_parameters: usize,
}

/// Diagnostics for an entirely validated update.
#[derive(Debug)]
pub struct UpdateStats {
    /// Gradient stability and clipping statistics.
    pub gradients: GradientStats,
    /// L2 of new parameter values, including those without a gradient.
    pub parameter_l2: f64,
    /// L2 of the actual parameter difference after the step.
    pub update_l2: f64,
    /// RMS of that difference over elements that had a gradient.
    pub update_rms: f64,
    /// Rate and decay by active group.
    pub group_rates: BTreeMap<Group, GroupRate>,
}

/// A configuration, gradient, weight or state cannot be used safely.
#[derive(Debug, thiserror::Error)]
pub enum OptimError {
    /// Invalid optimiser hyperparameters.
    #[error("{0}")]
    Config(&'static str),
    /// Unassigned, duplicate, malformed or incompatible parameter.
    #[error("invalid optimiser parameter membership: {0}")]
    Membership(String),
    /// Missing, malformed or unexpected gradients.
    #[error("invalid gradients: {0}")]
    Gradient(String),
    /// A numeric invariant failed before the update could commit.
    #[error("nonfinite {0}")]
    Nonfinite(&'static str),
    /// The update count exceeds the representable range.
    #[error("optimiser update count overflow")]
    StepOverflow,
    /// Optimiser record is incompatible with the model, recipe or step.
    #[error("invalid optimiser record: {0}")]
    Record(String),
    /// Native Burnpack operation failed.
    #[error(transparent)]
    Pack(#[from] burn_pack::Error),
}

#[derive(Clone, Debug)]
struct Slot {
    step: OptimizerStep,
    first: Tensor<1>,
    second: Option<Tensor<1>>,
}

/// Transactional FP32 optimiser. The model stays untouched if any update fails.
#[derive(Debug)]
pub struct GroupedOptimizer {
    config: OptimizerConfig,
    membership: Vec<Membership>,
    index: HashMap<ParamId, usize>,
    slots: HashMap<ParamId, Slot>,
}

struct LiveParam {
    id: ParamId,
    shape: Vec<usize>,
    f32: bool,
    trainable: bool,
}

impl GroupedOptimizer {
    /// Assign all unique dense or Loop parameters by their architectural roles.
    pub fn for_model(model: &Model, config: OptimizerConfig) -> Result<Self, OptimError> {
        let assignments = parameter_layout(model.config())
            .map_err(|error| OptimError::Membership(error.to_string()))?
            .into_iter()
            .map(|spec| Assignment {
                name: spec.name,
                aliases: spec.aliases,
                group: match spec.kind {
                    ParamKind::AttentionMatrix
                    | ParamKind::MlpMatrix
                    | ParamKind::NgramProjection => Group::Matrix,
                    ParamKind::Embedding => Group::Embedding,
                    ParamKind::NgramTable => Group::NgramTable,
                    ParamKind::NormScale | ParamKind::NormGateMatrix | ParamKind::Scalar => {
                        Group::Scale
                    }
                },
            });
        Self::new(model, config, assignments)
    }

    /// Assign every unique floating parameter explicitly. Frozen entries must
    /// already have gradients disabled on the supplied autodiff module.
    pub fn new<M: Module>(
        model: &M,
        config: OptimizerConfig,
        assignments: impl IntoIterator<Item = Assignment>,
    ) -> Result<Self, OptimError> {
        config.validate()?;
        #[derive(Default)]
        struct Inventory {
            path: String,
            params: BTreeMap<String, LiveParam>,
            duplicate: Option<String>,
        }
        impl ModuleVisitor for Inventory {
            fn enter_module(&mut self, name: &str, _: &str) {
                if !self.path.is_empty() {
                    self.path.push('.');
                }
                self.path.push_str(name);
            }
            fn exit_module(&mut self, _: &str, _: &str) {
                self.path.truncate(self.path.rfind('.').unwrap_or(0));
            }
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let value = param.val();
                let info = LiveParam {
                    id: param.id,
                    shape: value.dims().to_vec(),
                    f32: value.dtype() == DType::F32,
                    trainable: value.is_require_grad(),
                };
                if self.params.insert(self.path.clone(), info).is_some() {
                    self.duplicate = Some(self.path.clone());
                }
            }
        }
        let mut inventory = Inventory::default();
        model.visit(&mut inventory);
        if let Some(name) = inventory.duplicate {
            return Err(OptimError::Membership(name));
        }
        let mut assignments: Vec<_> = assignments.into_iter().collect();
        assignments.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        let mut aliases = HashSet::new();
        let mut membership = Vec::with_capacity(assignments.len());
        let mut index = HashMap::with_capacity(assignments.len());
        for assignment in assignments {
            let Some(live) = inventory.params.remove(&assignment.name) else {
                return Err(OptimError::Membership(assignment.name));
            };
            if !live.f32
                || (live.trainable == (assignment.group == Group::Frozen))
                || live.shape.is_empty()
                || live.shape.contains(&0)
                || (assignment.group == Group::Matrix && live.shape.len() != 2)
                || !aliases.insert(assignment.name.clone())
                || assignment
                    .aliases
                    .iter()
                    .any(|a| a.is_empty() || !aliases.insert(a.clone()))
                || index.insert(live.id, membership.len()).is_some()
            {
                return Err(OptimError::Membership(assignment.name));
            }
            membership.push(Membership {
                assignment,
                id: live.id.val(),
                shape: live.shape,
            });
        }
        if let Some(name) = inventory.params.into_keys().next() {
            return Err(OptimError::Membership(name));
        }
        if membership
            .iter()
            .all(|member| member.assignment.group == Group::Frozen)
        {
            return Err(OptimError::Config(
                "optimiser needs at least one trainable parameter",
            ));
        }
        Ok(Self {
            config,
            membership,
            index,
            slots: HashMap::new(),
        })
    }

    /// Canonical path-sorted membership; aliases do not allocate slots.
    pub fn membership(&self) -> &[Membership] {
        &self.membership
    }

    /// The recipe used for all updates and state restoration.
    pub fn config(&self) -> OptimizerConfig {
        self.config
    }

    /// Number of parameters with an optimiser slot, excluding frozen and unused ones.
    pub fn state_len(&self) -> usize {
        self.slots.len()
    }

    /// Apply one token-normalised, globally clipped, decoupled update.
    /// Absent gradients leave parameters and their individual step unchanged;
    /// this matters for conditional parameters such as Loop's learned injection.
    pub fn step<M: Module>(
        &mut self,
        model: &M,
        mut gradients: GradientsParams,
        normalizer: u64,
        max_grad_norm: f64,
        rate_multiplier: f64,
    ) -> Result<(M, UpdateStats), OptimError> {
        if !(0.0..=1.0).contains(&rate_multiplier) {
            return Err(OptimError::Config("rate multiplier must be in [0,1]"));
        }
        let stats = stability::clip(model, &mut gradients, normalizer, max_grad_norm)?;
        let mut update = Update {
            optim: self,
            gradients,
            multiplier: rate_multiplier,
            slots: HashMap::new(),
            seen: HashSet::new(),
            checks: None,
            elements: 0,
            group_rates: BTreeMap::new(),
            error: None,
        };
        let next_model = model.clone().map(&mut update);
        if let Some(error) = update.error {
            return Err(error);
        }
        if update.seen.len() != self.membership.len()
            || !update.gradients.is_empty()
            || update.elements == 0
        {
            return Err(OptimError::Gradient(
                "missing, foreign, or duplicate parameter".into(),
            ));
        }
        let Some((parameter_l2, update_l2)) = update.checks.and_then(UpdateChecks::finish) else {
            return Err(OptimError::Nonfinite(
                "parameter, optimiser state or update norm",
            ));
        };
        let update_rms = update_l2 / (update.elements as f64).sqrt();
        let group_rates = update.group_rates;
        self.slots.extend(update.slots);
        Ok((
            next_model,
            UpdateStats {
                gradients: stats,
                parameter_l2,
                update_l2,
                update_rms,
                group_rates,
            },
        ))
    }

    /// Write every moment and update counter as a native Burnpack record.
    pub fn save_state(&self, path: &Path) -> Result<(), OptimError> {
        let mut tensors = Vec::new();
        let mut steps = Vec::with_capacity(self.membership.len());
        for member in &self.membership {
            let name = &member.assignment.name;
            let slot = self.slots.get(&ParamId::from(member.id));
            steps.push((
                format!("{name}.step"),
                Scalar::UInt(slot.map_or(0, |s| s.step.get())),
            ));
            if let Some(slot) = slot {
                let states = [
                    ("first", Some(&slot.first)),
                    ("second", slot.second.as_ref()),
                ];
                for (field, value) in states {
                    if let Some(value) = value {
                        let (bytes, shape, dtype) = value.to_data().into_parts();
                        tensors.push(burn_pack::Tensor::new(
                            format!("{name}.{field}"),
                            dtype,
                            shape,
                            Some(member.id),
                            bytes,
                        ));
                    }
                }
            }
        }
        let mut pack = Writer::new(tensors);
        for (name, value) in steps {
            pack = pack.with_scalar(&name, value);
        }
        pack.write_to_file(path)?;
        Ok(())
    }

    /// Restore a complete native record into an optimiser built for the loaded
    /// module. `device` may be autodiff; state is always on its inner device.
    pub fn load_state(
        &mut self,
        path: &Path,
        device: &Device,
        completed: OptimizerStep,
    ) -> Result<(), OptimError> {
        let reader = Reader::from_file_exact(path)?;
        let mut counters = reader.scalars().clone();
        let mut tensors: BTreeMap<_, _> = reader
            .into_tensors()?
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        let mut slots = HashMap::new();
        let device = device.clone().without_autodiff();
        for member in &self.membership {
            let name = &member.assignment.name;
            let Some(Scalar::UInt(step)) = counters.remove(&format!("{name}.step")) else {
                return Err(OptimError::Record(name.clone()));
            };
            if step == 0 {
                continue;
            }
            let algorithm = self
                .config
                .algorithm(member.assignment.group)
                .ok_or_else(|| OptimError::Record(name.clone()))?;
            if step > completed.get() {
                return Err(OptimError::Record(name.clone()));
            }
            let mut take = |field: &str| -> Result<Tensor<1>, OptimError> {
                let key = format!("{name}.{field}");
                let t = tensors
                    .remove(&key)
                    .ok_or_else(|| OptimError::Record(key.clone()))?;
                let (_, dtype, shape, id, bytes) = t.into_parts()?;
                let elements = member
                    .shape
                    .iter()
                    .try_fold(1usize, |n, &axis| n.checked_mul(axis));
                if dtype != DType::F32
                    || id != Some(member.id)
                    || shape.len() != 1
                    || Some(shape[0]) != elements
                {
                    return Err(OptimError::Record(key));
                }
                let data = TensorData::from_bytes(bytes, shape, dtype);
                let data_finite = data
                    .as_slice::<f32>()
                    .map_err(|_| OptimError::Record(key.clone()))?
                    .iter()
                    .all(|v| v.is_finite() && (field != "second" || *v >= 0.0));
                if !data_finite {
                    return Err(OptimError::Record(key));
                }
                Ok(Tensor::from_data(data, &device))
            };
            let first = take("first")?;
            let second = matches!(algorithm, MatrixOptimizer::AdamW(_))
                .then(|| take("second"))
                .transpose()?;
            slots.insert(
                ParamId::from(member.id),
                Slot {
                    step: OptimizerStep::new(step),
                    first,
                    second,
                },
            );
        }
        if !counters.is_empty() || !tensors.is_empty() {
            return Err(OptimError::Record("unexpected tensors or counters".into()));
        }
        self.slots = slots;
        Ok(())
    }
}

struct Update<'a> {
    optim: &'a GroupedOptimizer,
    gradients: GradientsParams,
    multiplier: f64,
    slots: HashMap<ParamId, Slot>,
    seen: HashSet<ParamId>,
    checks: Option<UpdateChecks>,
    elements: usize,
    group_rates: BTreeMap<Group, GroupRate>,
    error: Option<OptimError>,
}

impl Update<'_> {
    fn transform<const D: usize>(
        &mut self,
        id: ParamId,
        value: Tensor<D>,
    ) -> Result<Tensor<D>, OptimError> {
        let Some(&index) = self.optim.index.get(&id) else {
            return Err(OptimError::Membership(id.to_string()));
        };
        let member = &self.optim.membership[index];
        let shape = value.dims();
        if !self.seen.insert(id) || shape.as_slice() != member.shape || value.dtype() != DType::F32
        {
            return Err(OptimError::Membership(member.assignment.name.clone()));
        }
        let weights = value
            .clone()
            .inner()
            .reshape([shape.iter().product::<usize>()]);
        let Some(gradient) = self.gradients.remove::<D>(id) else {
            UpdateChecks::feed(&mut self.checks, weights, None, None);
            return Ok(value);
        };
        let group = member.assignment.group;
        let algorithm = self
            .optim
            .config
            .algorithm(group)
            .ok_or_else(|| OptimError::Gradient(member.assignment.name.clone()))?;
        let rate = algorithm.rate();
        let lr = self.multiplier * rate.peak_lr;
        let delta = self.multiplier * rate.peak_decay;
        let (updated, slot) = update_parameter(
            algorithm,
            weights.clone(),
            gradient.reshape(weights.dims()),
            self.optim.slots.get(&id),
            &member.shape,
            lr,
            delta,
        )?;
        self.elements = self
            .elements
            .checked_add(weights.dims()[0])
            .ok_or(OptimError::StepOverflow)?;
        UpdateChecks::feed(
            &mut self.checks,
            updated.clone(),
            Some(weights),
            Some(&slot),
        );
        self.slots.insert(id, slot);
        self.group_rates
            .entry(group)
            .or_insert(GroupRate {
                peak: rate,
                lr,
                weight_decay: rate.weight_decay(),
                delta,
                updated_parameters: 0,
            })
            .updated_parameters += 1;
        let tracking = value.is_require_grad();
        let updated = updated.reshape(shape);
        Ok(if value.device().is_autodiff() {
            updated.autodiff().set_require_grad(tracking)
        } else {
            updated
        })
    }
}

impl ModuleMapper for Update<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.error.is_some() {
            return param;
        }
        let id = param.id;
        param.map(|value| match self.transform(id, value.clone()) {
            Ok(next) => next,
            Err(error) => {
                self.error = Some(error);
                value
            }
        })
    }
}

struct UpdateChecks {
    parameter_ss: Tensor<1>,
    update_ss: Tensor<1>,
    invalid: Tensor<1>,
}

impl UpdateChecks {
    fn feed(
        checks: &mut Option<Self>,
        weight: Tensor<1>,
        old: Option<Tensor<1>>,
        slot: Option<&Slot>,
    ) {
        let device = weight.device();
        let update_ss = match old {
            Some(old) => (weight.clone() - old).square().sum(),
            None => Tensor::zeros([1], &device),
        };
        let parameter_ss = weight.square().sum();
        let invalid = match slot {
            Some(s) => {
                let invalid = s.first.clone().is_finite().all().bool_not().float();
                match &s.second {
                    Some(v) => {
                        invalid
                            + (v.clone()
                                .is_finite()
                                .bool_and(v.clone().greater_equal_elem(0.0)))
                            .all()
                            .bool_not()
                            .float()
                    }
                    None => invalid,
                }
            }
            None => Tensor::zeros([1], &device),
        };
        *checks = Some(match checks.take() {
            Some(prior) => Self {
                parameter_ss: prior.parameter_ss + parameter_ss,
                update_ss: prior.update_ss + update_ss,
                invalid: prior.invalid + invalid,
            },
            None => Self {
                parameter_ss,
                update_ss,
                invalid,
            },
        });
    }

    fn finish(self) -> Option<(f64, f64)> {
        let data =
            Tensor::cat(vec![self.parameter_ss, self.update_ss, self.invalid], 0).into_data();
        let [w, u, invalid] = data.as_slice::<f32>().ok()? else {
            return None;
        };
        (w.is_finite() && u.is_finite() && *invalid == 0.0)
            .then(|| (f64::from(*w).sqrt(), f64::from(*u).sqrt()))
    }
}

/// AdamW: corrected first and second EMA with bias correction outside state;
/// Muon: `M = mu*M + g`, optionally `U = g + mu*M`, then quintic NS.
/// Both apply decoupled shrinkage to the old weights, never to the gradient.
fn update_parameter(
    algorithm: MatrixOptimizer,
    weights: Tensor<1>,
    gradient: Tensor<1>,
    old: Option<&Slot>,
    shape: &[usize],
    lr: f64,
    delta: f64,
) -> Result<(Tensor<1>, Slot), OptimError> {
    let step = old
        .map_or(OptimizerStep::ZERO, |s| s.step)
        .checked_next()
        .ok_or(OptimError::StepOverflow)?;
    let (direction, first, second) = match algorithm {
        MatrixOptimizer::AdamW(cfg) => {
            let first = gradient.clone() * (1.0 - cfg.beta1);
            let first = match old {
                Some(old) => old.first.clone() * cfg.beta1 + first,
                None => first,
            };
            let second = gradient.square() * (1.0 - cfg.beta2);
            let second = match old.and_then(|s| s.second.as_ref()) {
                Some(old) => old.clone() * cfg.beta2 + second,
                None => second,
            };
            let mh = first.clone() / (1.0 - cfg.beta1.powf(step.get() as f64));
            let vh = second.clone() / (1.0 - cfg.beta2.powf(step.get() as f64));
            let direction = mh / (vh.sqrt() + cfg.epsilon);
            (direction, first, Some(second))
        }
        MatrixOptimizer::Muon(cfg) => {
            let [rows, cols] = *shape else {
                return Err(OptimError::Config("Muon requires [out,in] matrices"));
            };
            let first = match old {
                Some(old) => old.first.clone() * cfg.momentum + gradient.clone(),
                None => gradient.clone(),
            };
            let direction = if cfg.nesterov {
                gradient + first.clone() * cfg.momentum
            } else {
                first.clone()
            };
            let scale = match cfg.scaling {
                MuonScaling::Standard => (rows as f64 / cols as f64).max(1.0).sqrt(),
                MuonScaling::RmsMatched => 0.2 * (rows.max(cols) as f64).sqrt(),
            };
            let direction =
                orthogonalize(direction.reshape([rows, cols]), cfg).reshape(first.dims()) * scale;
            (direction, first, None)
        }
    };
    Ok((
        weights * (1.0 - delta) - direction * lr,
        Slot {
            step,
            first,
            second,
        },
    ))
}

/// Approximate polar factor by `X <- aX + (bA+cA²)X`, `A = XXᵀ` [R33].
/// Normalise using max-absolute prescaling to avoid squaring extreme inputs;
/// zeros stay zero without a branch/readback. Transpose tall inputs so the
/// Gram matrix is formed over the smaller axis. All matrix ops stay on device.
fn orthogonalize(mut x: Tensor<2>, cfg: Muon) -> Tensor<2> {
    let [rows, cols] = x.dims();
    let transposed = rows > cols;
    if transposed {
        x = x.transpose();
    }
    let scale = x.clone().abs().max().clamp_min(cfg.epsilon);
    x = x / scale.clone().reshape([1, 1]);
    let norm = x.clone().square().sum().sqrt();
    let lower = scale.recip() * cfg.epsilon;
    let norm = norm
        .clone()
        .mask_where(norm.clone().lower(lower.clone()), lower);
    x = x / norm.reshape([1, 1]);
    let (a, b, c) = match cfg.orthogonalization {
        Orthogonalization::QuinticV1 => (3.4445, -4.7750, 2.0315),
    };
    for _ in 0..cfg.iterations {
        let gram = x.clone().matmul(x.clone().transpose());
        let polynomial = gram.clone() * b + gram.clone().matmul(gram) * c;
        x = x.clone() * a + polynomial.matmul(x);
    }
    if transposed { x.transpose() } else { x }
}

#[cfg(test)]
mod tests;
