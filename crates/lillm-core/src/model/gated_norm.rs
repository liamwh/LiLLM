use burn::module::{Module, Param};
use burn::prelude::{Device, Tensor};
use burn::tensor::{
    DType,
    activation::{sigmoid, silu},
};
use rand_chacha::ChaCha20Rng;
use serde::Serialize;

use super::mlp::linear;
use super::rms_norm::rms_norm;
use super::{LogicalLayer, ModelError, normal_param};

/// The two bias-free projections of a per-token gate, excluding the RMS gain.
/// LiLLM's single-stream adaptation of [R47 §2.2](https://arxiv.org/html/2608.30320v1#S2.SS2).
#[derive(Module, Debug)]
pub(super) struct BottleneckGate {
    down: Param<Tensor<2>>,
    up: Param<Tensor<2>>,
}

impl BottleneckGate {
    pub(super) fn new(width: usize, rank: usize, rng: &mut ChaCha20Rng, dev: &Device) -> Self {
        // Both matrices start nonzero. The smaller up scale keeps logits near
        // zero and gates near 0.5, not 1.0, while both projections can learn.
        Self {
            down: normal_param(rng, [rank, width], (width as f64).sqrt().recip(), dev),
            up: normal_param(rng, [width, rank], 0.1 / (rank as f64).sqrt(), dev),
        }
    }

    /// `[B,T,d] -> [B,T,r] -> [B,T,d]`. Matmuls follow the model's linear
    /// path; evaluate SiLU and sigmoid in FP32 before casting back.
    pub(super) fn values(&self, z: Tensor<3>) -> Tensor<3> {
        let dtype = z.dtype();
        let h = silu(linear(z, &self.down).cast(DType::F32)).cast(dtype);
        sigmoid(linear(h, &self.up).cast(DType::F32))
    }
}

/// Shared attention/MLP input read. In the baseline, this is exactly RMSNorm.
/// The gate depends on `z = RMSNorm(x; gamma)` and multiplies `z`, never `x`.
pub(super) fn pre_norm(
    x: Tensor<3>,
    gamma: &Param<Tensor<1>>,
    eps: f64,
    gate: Option<&BottleneckGate>,
    sample: bool,
) -> (Tensor<3>, Option<GateSample>) {
    let z = rms_norm(x, gamma.val(), eps);
    let Some(gate) = gate else {
        return (z, None);
    };
    let dtype = z.dtype();
    let values = gate.values(z.clone());
    let gate_sample = sample.then(|| sample_prefix(&values));
    let output = (z.cast(DType::F32) * values).cast(dtype);
    let sample = gate_sample.map(|gate| GateSample([gate, sample_prefix(&output)]));
    (output, sample)
}

/// Detached gate and post-gate activation samples on-device, before readback.
pub(super) struct GateSample([Tensor<1>; 2]);

fn sample_prefix(x: &Tensor<3>) -> Tensor<1> {
    let [b, t, d] = x.dims();
    let (b, t, d) = (b.min(2), t.min(8), d.min(16));
    x.clone()
        .detach()
        .slice([0..b, 0..t, 0..d])
        .reshape([b * t * d])
        .cast(DType::F32)
}

/// Bounded statistics for one GatedNorm read. The diagnostic sample is the
/// first 2 batch rows, 8 token positions and 16 channels at most, including
/// padding. Quantiles use nearest sample indices; this is not a full-tensor
/// distribution. Ordinary forward and cached decode take no samples.
#[derive(Clone, Debug, Serialize)]
pub struct GateSummary {
    /// Number of sampled gate/activation pairs (at most 256).
    pub samples: usize,
    /// Fifth percentile of gate values.
    pub p05: f64,
    /// Median gate value.
    pub p50: f64,
    /// Ninety-fifth percentile of gate values.
    pub p95: f64,
    /// Fraction of sampled gates at or below 0.01 or at or above 0.99.
    pub saturation_fraction: f64,
    /// RMS magnitude of the sampled post-gate activations.
    pub activation_rms: f64,
    /// Maximum absolute activation in the same bounded sample.
    #[serde(skip)]
    pub activation_max_abs: f64,
    /// Raw count used for the saturation fraction.
    #[serde(skip)]
    pub saturated: usize,
}

/// Both pre-norm reads of one logical block application.
#[derive(Clone, Debug, Serialize)]
pub struct LayerGateSummary {
    /// Physical block and recurrent iteration for the application.
    pub layer: LogicalLayer,
    /// Pre-attention gate.
    pub attention: GateSummary,
    /// Pre-MLP gate.
    pub mlp: GateSummary,
}

/// Transfer only the bounded samples, once per diagnostic pass.
pub(super) fn summarize(
    layers: Vec<(LogicalLayer, GateSample, GateSample)>,
) -> Result<Vec<LayerGateSummary>, ModelError> {
    let Some((_, first, _)) = layers.first() else {
        return Ok(Vec::new());
    };
    let [n] = first.0[0].dims();
    let mut keys = Vec::with_capacity(layers.len());
    let mut tensors = Vec::with_capacity(4 * layers.len());
    for (layer, attention, mlp) in layers {
        keys.push(layer);
        tensors.extend(attention.0);
        tensors.extend(mlp.0);
    }
    let data = Tensor::cat(tensors, 0).into_data();
    let values = data
        .as_slice::<f32>()
        .map_err(|_| ModelError::GateDiagnostics)?;
    keys.into_iter()
        .zip(values.chunks_exact(4 * n))
        .map(|(layer, values)| {
            let (attention, mlp) = values.split_at(2 * n);
            Ok(LayerGateSummary {
                layer,
                attention: summarize_sample(&attention[..n], &attention[n..], 1.0)?,
                mlp: summarize_sample(&mlp[..n], &mlp[n..], 1.0)?,
            })
        })
        .collect()
}

pub(super) fn summarize_sample(
    gate: &[f32],
    activation: &[f32],
    upper: f32,
) -> Result<GateSummary, ModelError> {
    if gate.iter().chain(activation).any(|x| !x.is_finite()) {
        return Err(ModelError::GateDiagnostics);
    }
    let n = gate.len();
    let saturated = gate
        .iter()
        .filter(|&&g| g <= 0.01 * upper || g >= 0.99 * upper)
        .count();
    let (sum_square, max_abs) = activation.iter().fold((0.0, 0.0_f64), |(sum, max), &x| {
        let x = f64::from(x);
        (sum + x.powi(2), max.max(x.abs()))
    });
    let mut ordered = [0.0; 256];
    ordered[..n].copy_from_slice(gate);
    ordered[..n].sort_unstable_by(f32::total_cmp);
    let quantile = |p: usize| f64::from(ordered[((n - 1) * p + 50) / 100]);
    Ok(GateSummary {
        samples: n,
        p05: quantile(5),
        p50: quantile(50),
        p95: quantile(95),
        saturation_fraction: saturated as f64 / n as f64,
        activation_rms: (sum_square / activation.len() as f64).sqrt(),
        activation_max_abs: max_abs,
        saturated,
    })
}

#[cfg(test)]
mod tests;
