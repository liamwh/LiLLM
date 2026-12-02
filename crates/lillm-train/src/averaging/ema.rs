use std::collections::{HashMap, HashSet};

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::{Bool, Device, Tensor};
use burn::tensor::DType;
use lillm_core::config::ModelConfig;
use lillm_core::model::Model;
use lillm_core::units::OptimizerStep;
use lillm_data::units::TokenCount;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::AveragingError;
use crate::config::Sha256Digest;

/// First committed boundary eligible to seed EMA from its raw model weights.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "unit", rename_all = "snake_case", deny_unknown_fields)]
pub enum EmaStart {
    /// A threshold in completed optimiser updates. Step zero is the initial model.
    Steps {
        /// First eligible step.
        step: OptimizerStep,
    },
    /// A threshold in cumulative valid targets, excluding padding and retries.
    ValidTokens {
        /// First eligible valid token count.
        tokens: TokenCount,
    },
}

/// Smoothing schedule applied on every successful optimiser update after seeding.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "unit", rename_all = "snake_case", deny_unknown_fields)]
pub enum EmaDecay {
    /// Constant retention coefficient per optimiser update.
    Beta {
        /// Retention in `[0, 1)`.
        beta: f64,
    },
    /// Half-life in optimiser updates.
    Steps {
        /// Positive half-life for the original weight contribution.
        half_life: f64,
    },
    /// Half-life in valid tokens, using each committed update's actual token count.
    ValidTokens {
        /// Positive half-life for the original weight contribution.
        half_life: f64,
    },
}

/// Optional trainer-side averaging. A missing config disables EMA.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmaConfig {
    /// First eligible committed boundary. Defaults to the initial raw weights.
    #[serde(default = "initial_step")]
    pub start: EmaStart,
    /// Per-update or token-weighted decay.
    pub decay: EmaDecay,
}

fn initial_step() -> EmaStart {
    EmaStart::Steps {
        step: OptimizerStep::ZERO,
    }
}

impl EmaConfig {
    /// Reject a nonfinite, static or negative decay before training starts.
    pub fn validate(self) -> Result<(), AveragingError> {
        let valid = match self.decay {
            EmaDecay::Beta { beta } => (0.0..1.0).contains(&beta),
            EmaDecay::Steps { half_life } | EmaDecay::ValidTokens { half_life } => {
                half_life.is_finite() && half_life > 0.0
            }
        };
        if !valid || self.decay.coefficients(1, 1).1 as f32 == 0.0 {
            return Err(AveragingError::Invalid("invalid EMA beta or half-life"));
        }
        Ok(())
    }

    fn reached(self, pos: EmaPosition) -> bool {
        match self.start {
            EmaStart::Steps { step } => pos.step >= step,
            EmaStart::ValidTokens { tokens } => pos.valid_tokens >= tokens,
        }
    }
}

impl EmaDecay {
    // For elapsed x, retention is exp(-ln(2) * x / half_life). Compute the
    // incoming coefficient with expm1 so long half-lives retain small updates.
    fn coefficients(self, steps: u64, tokens: u64) -> (f64, f64) {
        let (elapsed, half_life) = match self {
            Self::Beta { beta } => {
                return if steps == 1 {
                    (beta, 1.0 - beta)
                } else {
                    let exponent = steps as f64 * beta.ln();
                    (exponent.exp(), -exponent.exp_m1())
                };
            }
            Self::Steps { half_life } => (steps, half_life),
            Self::ValidTokens { half_life } => (tokens, half_life),
        };
        let exponent = -std::f64::consts::LN_2 * (elapsed as f64 / half_life);
        (exponent.exp(), -exponent.exp_m1())
    }
}

/// An atomically committed optimiser and valid-token cursor.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmaPosition {
    /// Completed optimiser updates.
    pub step: OptimizerStep,
    /// Valid targets processed by those updates.
    pub valid_tokens: TokenCount,
}

impl EmaPosition {
    fn valid(self) -> bool {
        (self.step.get() == 0) == (self.valid_tokens.get() == 0)
            && self.step.get() <= self.valid_tokens.get()
    }

    fn advance_from(self, previous: Self) -> bool {
        previous.step.checked_next() == Some(self.step) && self.valid_tokens > previous.valid_tokens
    }
}

/// Metadata stored alongside the native FP32 EMA record, even before activation.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmaMetadata {
    config: EmaConfig,
    last: EmaPosition,
    activation: Option<Activation>,
    updates: OptimizerStep,
    parameter_digest: Sha256Digest,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Activation {
    at: EmaPosition,
    previous: Option<EmaPosition>,
}

impl EmaMetadata {
    /// Whether this checkpoint must contain the FP32 EMA record.
    pub fn is_active(&self) -> bool {
        self.activation.is_some()
    }

    /// Frozen configuration for this side state.
    pub fn config(self) -> EmaConfig {
        self.config
    }

    /// Most recent committed boundary, including before activation.
    pub fn last(self) -> EmaPosition {
        self.last
    }

    /// Boundary whose raw parameters seeded the average, without bias correction.
    pub fn initialised_at(self) -> Option<EmaPosition> {
        self.activation.map(|activation| activation.at)
    }

    /// Number of recurrence applications after the initial copy.
    pub fn updates(self) -> OptimizerStep {
        self.updates
    }

    /// Effective retention of the initial weights under the configured decay,
    /// calculated from the exact committed counters rather than rounded products.
    pub fn effective_decay(self) -> Option<f64> {
        let at = self.initialised_at()?;
        if self.updates == OptimizerStep::ZERO {
            return Some(1.0);
        }
        let tokens = self
            .last
            .valid_tokens
            .get()
            .checked_sub(at.valid_tokens.get())?;
        Some(self.config.decay.coefficients(self.updates.get(), tokens).0)
    }

    /// Validate persisted config and chronology independently of loading tensors.
    pub fn validate(
        self,
        config: EmaConfig,
        step: OptimizerStep,
        valid_tokens: TokenCount,
    ) -> Result<(), AveragingError> {
        config.validate()?;
        let last = EmaPosition { step, valid_tokens };
        let chronology = match self.activation {
            None => self.updates == OptimizerStep::ZERO && !config.reached(last),
            Some(Activation { at, previous }) => {
                let crossed = match previous {
                    None => at.step == OptimizerStep::ZERO,
                    Some(before) => {
                        before.valid() && at.advance_from(before) && !config.reached(before)
                    }
                };
                let elapsed = last.valid_tokens.get().checked_sub(at.valid_tokens.get());
                crossed
                    && at.valid()
                    && config.reached(at)
                    && last.step.checked_since(at.step) == Some(self.updates.get())
                    && elapsed.is_some_and(|tokens| {
                        if self.updates == OptimizerStep::ZERO {
                            tokens == 0
                        } else {
                            tokens >= self.updates.get()
                        }
                    })
            }
        };
        if self.config != config || self.last != last || !last.valid() || !chronology {
            return Err(AveragingError::Invalid(
                "EMA checkpoint configuration or counters",
            ));
        }
        Ok(())
    }
}

/// Exact EMA side state. The detached FP32 model lives on the inner model
/// device; updates do not copy checkpoint tensors through the host.
#[derive(Debug)]
pub struct EmaState {
    metadata: EmaMetadata,
    architecture: ModelConfig,
    device: Device,
    layout: Vec<Parameter>,
    weights: Option<Model>,
}

impl EmaState {
    /// Set up a fresh run at the initial raw model. A delayed policy allocates
    /// no accumulators until the first eligible committed boundary.
    pub fn new(
        config: EmaConfig,
        model: &Model,
        step: OptimizerStep,
        valid_tokens: TokenCount,
    ) -> Result<Self, AveragingError> {
        config.validate()?;
        let last = EmaPosition { step, valid_tokens };
        if step != OptimizerStep::ZERO || !last.valid() {
            return Err(AveragingError::Invalid(
                "fresh EMA requires the initial model",
            ));
        }
        let layout = inventory(model)?;
        let activation = config.reached(last).then_some(Activation {
            at: last,
            previous: None,
        });
        let mut state = Self {
            metadata: EmaMetadata {
                config,
                last,
                activation,
                updates: OptimizerStep::ZERO,
                parameter_digest: layout_digest(&layout),
            },
            architecture: model.config().clone(),
            device: model.device(),
            layout,
            weights: None,
        };
        if activation.is_some() {
            let captured = state.raw(model, true)?;
            check_tensors(
                captured
                    .tensors
                    .into_values()
                    .map(|value| value.is_finite().all()),
            )?;
            state.weights = Some(model.valid());
        }
        Ok(state)
    }

    /// Restore exactly the native side record. An enabled active EMA must have
    /// a record; a pending policy must have none. Membership, freezing and the
    /// original model's device must agree with the restored raw trainer.
    pub fn restore(
        config: EmaConfig,
        metadata: EmaMetadata,
        weights: Option<Model>,
        raw: &Model,
        step: OptimizerStep,
        valid_tokens: TokenCount,
    ) -> Result<Self, AveragingError> {
        metadata.validate(config, step, valid_tokens)?;
        let layout = inventory(raw)?;
        if metadata.parameter_digest != layout_digest(&layout)
            || metadata.activation.is_some() != weights.is_some()
        {
            return Err(AveragingError::Invalid(
                "missing, unexpected or mismatched EMA state",
            ));
        }
        let state = Self {
            metadata,
            architecture: raw.config().clone(),
            device: raw.device(),
            layout,
            weights,
        };
        if let Some(weights) = &state.weights {
            if weights.config() != raw.config()
                || weights.device() != state.device.clone().without_autodiff()
            {
                return Err(AveragingError::Invalid("EMA record architecture or device"));
            }
            let mut raw = state.raw(raw, true)?.tensors;
            let mut captured = capture(weights, &state.layout, false, true)?.tensors;
            let check_identity = metadata.updates == OptimizerStep::ZERO;
            let mut checks = Vec::with_capacity(state.layout.len());
            for parameter in &state.layout {
                let averaged = captured
                    .remove(&parameter.id)
                    .ok_or_else(invalid_parameter)?;
                let current = raw.remove(&parameter.id).ok_or_else(invalid_parameter)?;
                let check = if check_identity || !parameter.trainable {
                    averaged
                        .clone()
                        .is_finite()
                        .all()
                        .bool_and(averaged.equal(current).all())
                } else {
                    averaged.is_finite().all()
                };
                checks.push(check);
            }
            check_tensors(checks)?;
        }
        Ok(state)
    }

    /// Observe exactly the next committed optimiser update. Do not call for a
    /// failed update, evaluation or accumulation micro-step. No state changes
    /// unless both the transition and all active FP32 weights are valid.
    #[tracing::instrument(level = "debug", skip_all, fields(step = step.get()), err)]
    pub fn commit(
        &mut self,
        model: &Model,
        step: OptimizerStep,
        valid_tokens: TokenCount,
    ) -> Result<(), AveragingError> {
        let next = EmaPosition { step, valid_tokens };
        let previous = self.metadata.last;
        if !next.advance_from(previous) {
            return Err(AveragingError::Invalid(
                "EMA requires exactly the next committed update",
            ));
        }
        let active = self.metadata.config.reached(next);
        let mut current = self.raw(model, active)?.tensors;
        if active {
            if let Some(old) = &self.weights {
                let delta = next.valid_tokens.get() - previous.valid_tokens.get();
                let (retention, incoming) = self.metadata.config.decay.coefficients(1, delta);
                let mut blend = Blend {
                    current: &mut current,
                    layout: &self.layout,
                    index: 0,
                    retention,
                    incoming,
                    checks: Vec::with_capacity(self.layout.len()),
                    failed: false,
                };
                let updated = old.clone().map(&mut blend);
                if blend.failed || blend.index != self.layout.len() || !blend.current.is_empty() {
                    return Err(invalid_parameter());
                }
                check_tensors(blend.checks)?;
                let updates = self
                    .metadata
                    .updates
                    .checked_next()
                    .ok_or(AveragingError::Invalid("EMA update count overflow"))?;
                self.weights = Some(updated);
                self.metadata.updates = updates;
            } else {
                check_tensors(current.into_values().map(|value| value.is_finite().all()))?;
                self.weights = Some(model.valid());
                self.metadata.activation = Some(Activation {
                    at: next,
                    previous: Some(previous),
                });
            }
        }
        self.metadata.last = next;
        Ok(())
    }

    /// Metadata for the corresponding immutable native weight record.
    pub fn metadata(&self) -> EmaMetadata {
        self.metadata
    }

    /// Detached FP32 decoder or `None` when the activation threshold has not been reached.
    pub fn weights(&self) -> Option<&Model> {
        self.weights.as_ref()
    }

    fn raw(&self, model: &Model, collect: bool) -> Result<Captured, AveragingError> {
        if model.config() != &self.architecture || model.device() != self.device {
            return Err(AveragingError::Invalid(
                "EMA raw architecture or device changed",
            ));
        }
        capture(model, &self.layout, true, collect)
    }
}

#[derive(Debug)]
struct Parameter {
    id: ParamId,
    shape: Vec<usize>,
    trainable: bool,
}

fn inventory(model: &Model) -> Result<Vec<Parameter>, AveragingError> {
    struct Inventory {
        layout: Vec<Parameter>,
        ids: HashSet<ParamId>,
        failed: bool,
    }
    impl ModuleVisitor for Inventory {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let value = param.val();
            self.failed |= value.dtype() != DType::F32 || !self.ids.insert(param.id);
            self.layout.push(Parameter {
                id: param.id,
                shape: value.dims().to_vec(),
                trainable: is_trainable(&value),
            });
        }
    }
    let mut visit = Inventory {
        layout: Vec::new(),
        ids: HashSet::new(),
        failed: false,
    };
    model.visit(&mut visit);
    if visit.failed || visit.layout.is_empty() {
        return Err(invalid_parameter());
    }
    Ok(visit.layout)
}

fn is_trainable<const D: usize>(value: &Tensor<D>) -> bool {
    !value.device().is_autodiff() || value.is_require_grad()
}

fn layout_digest(layout: &[Parameter]) -> Sha256Digest {
    let mut hash = Sha256::new();
    hash.update(b"lillm-ema-parameter-layout-v1");
    for parameter in layout {
        hash.update(parameter.id.val().to_le_bytes());
        hash.update([u8::from(parameter.trainable)]);
        hash.update((parameter.shape.len() as u64).to_le_bytes());
        for &dimension in &parameter.shape {
            hash.update((dimension as u64).to_le_bytes());
        }
    }
    Sha256Digest::from(<[u8; 32]>::from(hash.finalize()))
}

// A concrete decoder has one storage tensor per semantic owner. Identifiers and
// shape are checked in traversal order; tied and recurrent uses do not add visits.
struct Captured {
    tensors: HashMap<ParamId, Tensor<1>>,
}

fn capture(
    model: &Model,
    layout: &[Parameter],
    raw: bool,
    collect: bool,
) -> Result<Captured, AveragingError> {
    struct Observe<'a> {
        layout: &'a [Parameter],
        index: usize,
        raw: bool,
        tensors: Option<HashMap<ParamId, Tensor<1>>>,
        failed: bool,
    }
    impl ModuleVisitor for Observe<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let value = param.val();
            let shape = value.dims();
            let matches = self.layout.get(self.index).is_some_and(|expected| {
                expected.id == param.id
                    && expected.shape == shape
                    && value.dtype() == DType::F32
                    && if self.raw {
                        expected.trainable == is_trainable(&value)
                    } else {
                        !value.device().is_autodiff()
                    }
            });
            self.index += 1;
            self.failed |= !matches;
            if matches && let Some(tensors) = &mut self.tensors {
                tensors.insert(
                    param.id,
                    value.inner().reshape([shape.iter().product::<usize>()]),
                );
            }
        }
    }
    let mut observe = Observe {
        layout,
        index: 0,
        raw,
        tensors: collect.then(|| HashMap::with_capacity(layout.len())),
        failed: false,
    };
    model.visit(&mut observe);
    if observe.failed || observe.index != layout.len() {
        return Err(invalid_parameter());
    }
    Ok(Captured {
        tensors: observe.tensors.unwrap_or_default(),
    })
}

fn invalid_parameter() -> AveragingError {
    AveragingError::Invalid("EMA parameter identity, shape, dtype or trainable membership")
}

/// Reduce tensor checks on device and synchronise once per active update.
fn check_tensors(checks: impl IntoIterator<Item = Tensor<1, Bool>>) -> Result<(), AveragingError> {
    let checks: Vec<_> = checks.into_iter().collect();
    let data = Tensor::cat(checks, 0).all().float().into_data();
    if data.as_slice::<f32>().is_ok_and(|x| x == [1.0]) {
        return Ok(());
    }
    Err(AveragingError::Invalid(
        "nonfinite EMA weights or changed frozen parameter",
    ))
}

struct Blend<'a> {
    current: &'a mut HashMap<ParamId, Tensor<1>>,
    layout: &'a [Parameter],
    index: usize,
    retention: f64,
    incoming: f64,
    checks: Vec<Tensor<1, Bool>>,
    failed: bool,
}

impl ModuleMapper for Blend<'_> {
    /// Apply `m' = beta*m + (1-beta)*theta` separately to each unique FP32
    /// parameter. Work on the non-autodiff device and leave frozen bits intact.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.failed {
            return param;
        }
        let Some(expected) = self.layout.get(self.index).filter(|x| x.id == param.id) else {
            self.failed = true;
            return param;
        };
        self.index += 1;
        let Some(current) = self.current.remove(&param.id) else {
            self.failed = true;
            return param;
        };
        param.map(|old| {
            let shape = old.dims();
            if !expected.trainable {
                self.checks
                    .push(old.clone().reshape(current.dims()).equal(current).all());
                return old;
            }
            let current = current.reshape(shape);
            let next = if self.retention as f32 == 0.0 {
                current
            } else {
                old * self.retention + current * self.incoming
            };
            self.checks.push(next.clone().is_finite().all());
            next
        })
    }
}
