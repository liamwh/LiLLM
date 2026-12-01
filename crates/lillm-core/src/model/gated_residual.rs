use burn::module::{Module, Param};
use burn::prelude::{Device, Tensor};
use burn::tensor::{DType, activation::sigmoid};
use rand_chacha::ChaCha20Rng;
use serde::Serialize;

use super::gated_norm::{BottleneckGate, GateSummary, summarize_sample};
use super::mlp::linear;
use super::rms_norm::rms_unit;
use super::{LogicalLayer, ModelError, normal_param};

/// The stored residual is `[B,T,K*d]`, with each token's branches contiguous.
/// Keeping it flat outside this module lets recurrence and reinjection add
/// corresponding elements without materialising a collapsed intermediate.
pub(super) fn expand(x: Tensor<3>, branches: usize) -> Tensor<3> {
    let [b, t, d] = x.dims();
    x.unsqueeze_dim::<4>(2)
        .repeat_dim(2, branches)
        .reshape([b, t, branches * d])
}

/// Branch mean in FP32, before final RMSNorm or diagnostic readout.
pub(super) fn collapse(x: Tensor<3>, branches: usize) -> Tensor<3> {
    let [b, t, width] = x.dims();
    let d = width / branches;
    let dtype = x.dtype();
    x.reshape([b, t, branches, d])
        .cast(DType::F32)
        .mean_dim(2)
        .reshape([b, t, d])
        .cast(dtype)
}

/// One sublayer's bias-free branch gates (spec §4.2.4, adapted from [R47]).
#[derive(Module, Debug)]
pub(super) struct ResidualGate {
    read: BottleneckGate,
    write: Param<Tensor<2>>,
    #[module(skip)]
    branches: usize,
}

impl ResidualGate {
    pub(super) fn new(
        width: usize,
        branches: usize,
        rank: usize,
        rng: &mut ChaCha20Rng,
        device: &Device,
    ) -> Self {
        Self {
            read: BottleneckGate::new(width, rank, rng, device),
            // Nonzero independent rows start writes near 1 but break branch symmetry.
            write: normal_param(rng, [branches, width], 0.1 / (width as f64).sqrt(), device),
            branches,
        }
    }

    /// Separate branch RMSNorms give N; both gates depend on `a = concat(N)/K`.
    /// Return `mean_i(G_i * N_i)` for the sublayer and the pending write scales
    /// `2*sigmoid(W*a)`. RMS, gating nonlinearities and the read mean use FP32;
    /// the linear projections and returned sublayer input use compute dtype.
    pub(super) fn read(
        &self,
        state: &Tensor<3>,
        gain: &Param<Tensor<1>>,
        eps: f64,
        sample: bool,
    ) -> (Tensor<3>, PendingWrite) {
        let [b, t, width] = state.dims();
        let k = self.branches;
        let d = width / k;
        let dtype = state.dtype();
        let gain = gain.val().cast(DType::F32).reshape([1, 1, k, d]);
        let norm = rms_unit(state.clone().reshape([b, t, k, d]), eps) * gain;
        let a = norm
            .clone()
            .reshape([b, t, width])
            .div_scalar(k as f64)
            .cast(dtype);
        let gate = self.read.values(a.clone()).reshape([b, t, k, d]);
        let read_sample = sample.then(|| sample_by_branch(&gate));
        let read = norm * gate;
        let read_sample = read_sample.map(|gate| Box::new([gate, sample_by_branch(&read)]));
        let scale = sigmoid(linear(a, &self.write).cast(DType::F32)).mul_scalar(2.0);
        (
            read.mean_dim(2).reshape([b, t, d]).cast(dtype),
            PendingWrite { scale, read_sample },
        )
    }
}

/// Keeps the write tied to the same pre-update state as the read.
pub(super) struct PendingWrite {
    scale: Tensor<3>,
    // Keep unsampled forward passes allocation-free.
    read_sample: Option<Box<[Tensor<2>; 2]>>,
}

impl PendingWrite {
    /// `R'_i = R_i + s_i*y`. Broadcast across channels, never across tokens.
    pub(super) fn apply(
        self,
        state: Tensor<3>,
        y: Tensor<3>,
    ) -> (Tensor<3>, Option<ResidualGateSample>) {
        let [b, t, k] = self.scale.dims();
        let [_, _, d] = y.dims();
        let dtype = state.dtype();
        let scale = self.scale.unsqueeze_dim::<4>(3);
        let write_sample = self
            .read_sample
            .map(|read| (*read, sample_by_branch(&scale)));
        let delta = y.cast(DType::F32).unsqueeze_dim::<4>(2) * scale;
        let sample = write_sample.map(|([gate, read], scale)| {
            ResidualGateSample([gate, read, scale, sample_by_branch(&delta)])
        });
        (
            (state.cast(DType::F32).reshape([b, t, k, d]) + delta)
                .reshape([b, t, k * d])
                .cast(dtype),
            sample,
        )
    }
}

/// Sample at most 2 batches, 8 token positions and 16 channels per branch.
/// Keep the branch axis separate, so a scalar write gate is sampled once per
/// token, not counted again for each channel in the update.
fn sample_by_branch(x: &Tensor<4>) -> Tensor<2> {
    let [b, t, k, d] = x.dims();
    let (b, t, d) = (b.min(2), t.min(8), d.min(16));
    x.clone()
        .detach()
        .slice([0..b, 0..t, 0..k, 0..d])
        .swap_dims(1, 2)
        .swap_dims(0, 1)
        .reshape([k, b * t * d])
}

pub(super) struct ResidualGateSample([Tensor<2>; 4]);

/// Bounded statistics for one branch of a gated residual sublayer. Like
/// [`GateSummary`], samples include padding and are not a full distribution.
#[derive(Clone, Debug, Serialize)]
pub struct BranchGateSummary {
    /// Zero-based branch index.
    pub branch: usize,
    /// Elementwise read gate in `[0,1]`; RMS is over `G_i * N_i` before the mean.
    pub read: GateSummary,
    /// Token-wise write scale in `[0,2]`; RMS is over the actual update `s_i*y`.
    /// Saturation means a scale at or below 0.02 or at or above 1.98.
    pub write: GateSummary,
}

/// Both gated residual sublayers of one logical block application.
#[derive(Clone, Debug, Serialize)]
pub struct LayerResidualGateSummary {
    /// Physical block and recurrent iteration for the application.
    pub layer: LogicalLayer,
    /// Attention branch statistics in branch order.
    pub attention: Vec<BranchGateSummary>,
    /// MLP branch statistics in branch order.
    pub mlp: Vec<BranchGateSummary>,
}

/// Transfer only bounded samples, in one readback for the forward pass.
pub(super) fn summarize(
    layers: Vec<(LogicalLayer, ResidualGateSample, ResidualGateSample)>,
) -> Result<Vec<LayerResidualGateSummary>, ModelError> {
    let Some((_, first, _)) = layers.first() else {
        return Ok(Vec::new());
    };
    let [k, n] = first.0[0].dims();
    let [_, m] = first.0[2].dims();
    let stride = 3 * n + m;
    let mut keys = Vec::with_capacity(layers.len());
    let mut tensors = Vec::with_capacity(2 * layers.len());
    for (layer, attention, mlp) in layers {
        keys.push(layer);
        for sample in [attention, mlp] {
            tensors.push(Tensor::cat(Vec::from(sample.0), 1).reshape([k * stride]));
        }
    }
    let data = Tensor::cat(tensors, 0).into_data();
    let values = data
        .as_slice::<f32>()
        .map_err(|_| ModelError::GateDiagnostics)?;
    let sublayer = |values: &[f32]| {
        values
            .chunks_exact(stride)
            .enumerate()
            .map(|(branch, values)| {
                let (read, tail) = values.split_at(2 * n);
                let (scale, update) = tail.split_at(m);
                Ok(BranchGateSummary {
                    branch,
                    read: summarize_sample(&read[..n], &read[n..], 1.0)?,
                    write: summarize_sample(scale, update, 2.0)?,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()
    };
    keys.into_iter()
        .zip(values.chunks_exact(2 * k * stride))
        .map(|(layer, values)| {
            let (attention, mlp) = values.split_at(k * stride);
            Ok(LayerResidualGateSummary {
                layer,
                attention: sublayer(attention)?,
                mlp: sublayer(mlp)?,
            })
        })
        .collect()
}
