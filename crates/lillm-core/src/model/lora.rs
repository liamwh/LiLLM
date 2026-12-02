//! Low-rank attention/FFN adapters, separate from the model's parameter record.

use std::collections::BTreeSet;
use std::sync::Arc;

use burn::module::{Module, Param};
use burn::prelude::{Device, Tensor};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::block::TransformerBlock;
use super::mlp::{linear, linear_with_precision};
use super::precision::MatmulPrecision;
use super::{Model, normal_param};

/// One bias-free projection in each physical transformer block.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    /// Attention query.
    Q,
    /// Attention key.
    K,
    /// Attention value.
    V,
    /// Attention output.
    O,
    /// SwiGLU gate; unavailable on ReLU² models.
    Gate,
    /// FFN input projection.
    Up,
    /// FFN output projection.
    Down,
}

/// Branch recipe; each listed target is adapted once per physical block.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoraConfig {
    /// Positive rank, no larger than the smaller dimension of any target.
    pub rank: usize,
    /// Positive FP32 scale numerator; the forward multiplier is `alpha / rank`.
    pub alpha: f64,
    /// Exact projection mapping (at least one; default Q and V).
    pub targets: BTreeSet<Projection>,
    /// Initialisation seed for A. B always starts at zero.
    pub seed: u64,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 4,
            alpha: 4.0,
            targets: [Projection::Q, Projection::V].into(),
            seed: 0,
        }
    }
}

/// Invalid recipe or attempt to attach an adapter to the wrong model.
#[derive(Debug, Error)]
pub enum LoraError {
    /// Rank, multiplier or target set is invalid.
    #[error("invalid LoRA rank, alpha or target set")]
    Config,
    /// Target is unavailable or too small for the requested rank.
    #[error("LoRA target {0:?} is absent or smaller than the requested rank")]
    Target(Projection),
    /// Adapter was built for another architecture or device.
    #[error("LoRA adapter architecture or device does not match the model")]
    Incompatible,
    /// Full-prefix forward input is invalid.
    #[error(transparent)]
    Forward(#[from] super::ModelError),
}

#[derive(Module, Debug)]
pub(super) struct Factors {
    a: Param<Tensor<2>>,
    b: Param<Tensor<2>>,
}

impl Factors {
    fn new(w: &Param<Tensor<2>>, rank: usize, rng: &mut ChaCha20Rng, device: &Device) -> Self {
        let [out, input] = w.val().dims();
        let a = normal_param(rng, [rank, input], (input as f64).sqrt().recip(), device);
        let b = Param::from_tensor(Tensor::zeros([out, rank], device));
        Self { a, b }
    }

    /// x Wᵀ + (α/r) (x Aᵀ) Bᵀ [R11]; do not materialise ΔW in training.
    fn forward(&self, x: Tensor<3>, w: &Param<Tensor<2>>, scale: f64) -> Tensor<3> {
        let delta = linear(linear(x.clone(), &self.a), &self.b).mul_scalar(scale);
        linear(x, w) + delta
    }

    /// W + (α/r) B A, in `[out,in]` storage order. The merged parameter is a
    /// leaf, not a graph connecting the exported weights to the adapters.
    fn merge(&self, w: Param<Tensor<2>>, scale: f64) -> Param<Tensor<2>> {
        let delta = self
            .b
            .val()
            .detach()
            .matmul(self.a.val().detach())
            .mul_scalar(scale);
        w.map(|value| {
            let require_grad = value.is_require_grad();
            value.add(delta).detach().set_require_grad(require_grad)
        })
    }
}

#[derive(Module, Debug)]
pub(super) struct BlockAdapters {
    q: Option<Factors>,
    k: Option<Factors>,
    v: Option<Factors>,
    o: Option<Factors>,
    gate: Option<Factors>,
    up: Option<Factors>,
    down: Option<Factors>,
    #[module(skip)]
    scale: f64,
}

impl BlockAdapters {
    fn new(
        block: &TransformerBlock,
        cfg: &LoraConfig,
        rng: &mut ChaCha20Rng,
        device: &Device,
    ) -> Result<Self, LoraError> {
        let mut build = |target| {
            cfg.targets
                .contains(&target)
                .then(|| {
                    let w = block.projection(target).ok_or(LoraError::Target(target))?;
                    if w.val().dims().into_iter().any(|dim| dim < cfg.rank) {
                        return Err(LoraError::Target(target));
                    }
                    Ok(Factors::new(w, cfg.rank, rng, device))
                })
                .transpose()
        };
        Ok(Self {
            q: build(Projection::Q)?,
            k: build(Projection::K)?,
            v: build(Projection::V)?,
            o: build(Projection::O)?,
            gate: build(Projection::Gate)?,
            up: build(Projection::Up)?,
            down: build(Projection::Down)?,
            scale: cfg.alpha / cfg.rank as f64,
        })
    }

    fn target(&self, projection: Projection) -> Option<&Factors> {
        match projection {
            Projection::Q => self.q.as_ref(),
            Projection::K => self.k.as_ref(),
            Projection::V => self.v.as_ref(),
            Projection::O => self.o.as_ref(),
            Projection::Gate => self.gate.as_ref(),
            Projection::Up => self.up.as_ref(),
            Projection::Down => self.down.as_ref(),
        }
    }

    pub(super) fn project(
        adapters: Option<&Self>,
        projection: Projection,
        x: Tensor<3>,
        w: &Param<Tensor<2>>,
        precision: MatmulPrecision,
    ) -> Tensor<3> {
        if let Some(adapters) = adapters
            && let Some(factors) = adapters.target(projection)
        {
            return factors.forward(x, w, adapters.scale);
        }
        linear_with_precision(x, w, precision)
    }

    pub(super) fn merge(&self, projection: Projection, w: Param<Tensor<2>>) -> Param<Tensor<2>> {
        match self.target(projection) {
            Some(factors) => factors.merge(w, self.scale),
            None => w,
        }
    }
}

/// Only adapter factors are Burn parameters. The base is deliberately not
/// contained here, so an optimiser over this module cannot allocate base state.
#[derive(Module, Debug)]
pub struct LoraAdapters {
    pub(super) blocks: Vec<BlockAdapters>,
    #[module(skip)]
    config: Arc<LoraConfig>,
    #[module(skip)]
    architecture_digest: Arc<str>,
}

impl LoraAdapters {
    /// Initialise A with fan-in-scaled Gaussian values and B with exact zeros.
    pub fn new(base: &Model, config: LoraConfig) -> Result<Self, LoraError> {
        let scale = (config.alpha / config.rank as f64) as f32;
        if config.rank == 0 || !scale.is_normal() || scale <= 0.0 || config.targets.is_empty() {
            return Err(LoraError::Config);
        }
        let device = base.device();
        let mut rng = ChaCha20Rng::seed_from_u64(config.seed);
        let blocks = base
            .blocks
            .iter()
            .map(|block| BlockAdapters::new(block, &config, &mut rng, &device))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            blocks,
            config: Arc::new(config),
            architecture_digest: base.architecture_digest.clone(),
        })
    }

    /// Initialisation and target mapping for this adapter.
    #[must_use]
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    pub(super) fn check(&self, model: &Model) -> Result<(), LoraError> {
        let device = self.config.targets.first().and_then(|&target| {
            self.blocks
                .first()?
                .target(target)
                .map(|p| p.a.val().device())
        });
        if self.architecture_digest != model.architecture_digest
            || device.as_ref() != Some(&model.device())
        {
            return Err(LoraError::Incompatible);
        }
        Ok(())
    }
}
