use burn::module::{Module, Param};
use burn::prelude::{Bool, Device, Tensor};
use burn::tensor::activation::{relu, silu};
use rand_chacha::ChaCha20Rng;

use crate::config::{Activation, ModelConfig};

use super::attention::attention;
use super::gated_norm::{BottleneckGate, GateSample, pre_norm};
use super::gated_residual::{PendingWrite, ResidualGate, ResidualGateSample};
use super::lora::{BlockAdapters, Projection};
use super::precision::MatmulPrecision;
use super::rms_norm::rms_norm;
use super::rope::{RopeAngles, rope};
use super::{InitConfig, MatrixStd, normal_param};

/// One physical, bias-free decoder block. Its fields define stable record paths.
#[derive(Module, Debug)]
pub(super) struct TransformerBlock {
    attn_norm: Param<Tensor<1>>,
    attn_q: Param<Tensor<2>>,
    attn_k: Param<Tensor<2>>,
    attn_v: Param<Tensor<2>>,
    attn_output: Param<Tensor<2>>,
    attn_q_norm: Option<Param<Tensor<1>>>,
    attn_k_norm: Option<Param<Tensor<1>>>,
    ffn_norm: Param<Tensor<1>>,
    ffn_gate: Option<Param<Tensor<2>>>,
    ffn_up: Param<Tensor<2>>,
    ffn_down: Param<Tensor<2>>,
    attn_norm_gate: Option<BottleneckGate>,
    ffn_norm_gate: Option<BottleneckGate>,
    attn_residual_gate: Option<ResidualGate>,
    ffn_residual_gate: Option<ResidualGate>,
}

struct Qkv {
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
}

pub(super) struct BlockInput<'a> {
    pub cfg: &'a ModelConfig,
    pub angles: &'a RopeAngles,
    pub mask: Tensor<4, Bool>,
    pub adapter: Option<&'a BlockAdapters>,
    pub precision: MatmulPrecision,
    pub capture_attention: bool,
    pub capture_gates: bool,
}

pub(super) enum SublayerGateSample {
    Norm(Box<GateSample>),
    Residual(Box<ResidualGateSample>),
}

struct Sublayer<'a> {
    norm: &'a Param<Tensor<1>>,
    norm_gate: Option<&'a BottleneckGate>,
    residual_gate: Option<&'a ResidualGate>,
}

// Keep the write-scale tensor inline on the unsampled forward path.
#[allow(clippy::large_enum_variant)]
enum PendingUpdate {
    Standard(Option<Box<GateSample>>),
    Branched(PendingWrite),
}

impl Sublayer<'_> {
    fn read(self, state: &Tensor<3>, eps: f64, sample: bool) -> (Tensor<3>, PendingUpdate) {
        if let Some(gate) = self.residual_gate {
            let (x, write) = gate.read(state, self.norm, eps, sample);
            (x, PendingUpdate::Branched(write))
        } else {
            let (x, gate) = pre_norm(state.clone(), self.norm, eps, self.norm_gate, sample);
            (x, PendingUpdate::Standard(gate.map(Box::new)))
        }
    }
}

impl PendingUpdate {
    fn apply(self, state: Tensor<3>, y: Tensor<3>) -> (Tensor<3>, Option<SublayerGateSample>) {
        match self {
            Self::Standard(sample) => (state + y, sample.map(SublayerGateSample::Norm)),
            Self::Branched(write) => {
                let (state, sample) = write.apply(state, y);
                (
                    state,
                    sample.map(|sample| SublayerGateSample::Residual(Box::new(sample))),
                )
            }
        }
    }
}

pub(super) struct BlockOutput {
    pub state: Tensor<3>,
    pub attention: Option<Tensor<4>>,
    pub attention_gate: Option<SublayerGateSample>,
    pub mlp_gate: Option<SublayerGateSample>,
}

impl TransformerBlock {
    pub(super) fn new(
        cfg: &ModelConfig,
        init: &InitConfig,
        residual_scale: f64,
        dev: &Device,
        rng: &mut ChaCha20Rng,
    ) -> Self {
        let s = cfg.shape();
        let d = s.d_model;
        let kv = s.n_kv_heads * s.d_head;
        let f = s.mlp.hidden;
        let width = cfg.residual_width();
        let branches = cfg.branches();
        let norm_rank = cfg.gate_rank().filter(|_| branches.is_none());
        let residual = branches.zip(cfg.gate_rank());
        let scale = |n| Param::from_tensor(Tensor::ones([n], dev));
        let mut matrix = |out, input, residual| {
            let input: usize = input;
            let std = match init.matrix_std {
                MatrixStd::FanInHalf => (input as f64).sqrt().recip(),
            };
            normal_param(
                rng,
                [out, input],
                std * if residual { residual_scale } else { 1.0 },
                dev,
            )
        };
        Self {
            attn_norm: scale(width),
            attn_q: matrix(d, d, false),
            attn_k: matrix(kv, d, false),
            attn_v: matrix(kv, d, false),
            attn_output: matrix(d, d, true),
            attn_q_norm: s.attention.qk_norm.then(|| scale(s.d_head)),
            attn_k_norm: s.attention.qk_norm.then(|| scale(s.d_head)),
            ffn_norm: scale(width),
            ffn_gate: (s.mlp.activation == Activation::Swiglu).then(|| matrix(f, d, false)),
            ffn_up: matrix(f, d, false),
            ffn_down: matrix(d, f, true),
            attn_norm_gate: norm_rank.map(|rank| BottleneckGate::new(d, rank, rng, dev)),
            ffn_norm_gate: norm_rank.map(|rank| BottleneckGate::new(d, rank, rng, dev)),
            attn_residual_gate: residual
                .map(|(k, rank)| ResidualGate::new(width, k, rank, rng, dev)),
            ffn_residual_gate: residual
                .map(|(k, rank)| ResidualGate::new(width, k, rank, rng, dev)),
        }
    }

    pub(super) fn projection(&self, projection: Projection) -> Option<&Param<Tensor<2>>> {
        Some(match projection {
            Projection::Q => &self.attn_q,
            Projection::K => &self.attn_k,
            Projection::V => &self.attn_v,
            Projection::O => &self.attn_output,
            Projection::Gate => self.ffn_gate.as_ref()?,
            Projection::Up => &self.ffn_up,
            Projection::Down => &self.ffn_down,
        })
    }

    pub(super) fn merge_lora(self, adapters: &BlockAdapters) -> Self {
        Self {
            attn_q: adapters.merge(Projection::Q, self.attn_q),
            attn_k: adapters.merge(Projection::K, self.attn_k),
            attn_v: adapters.merge(Projection::V, self.attn_v),
            attn_output: adapters.merge(Projection::O, self.attn_output),
            ffn_gate: self.ffn_gate.map(|w| adapters.merge(Projection::Gate, w)),
            ffn_up: adapters.merge(Projection::Up, self.ffn_up),
            ffn_down: adapters.merge(Projection::Down, self.ffn_down),
            ..self
        }
    }

    /// Project the sublayer input into `[B,H,T,Dh]`, applying Q/K RMSNorm
    /// before RoPE. The input has already been normalised by the chosen read.
    fn project(
        &self,
        x: Tensor<3>,
        cfg: &ModelConfig,
        angles: &RopeAngles,
        adapter: Option<&BlockAdapters>,
        precision: MatmulPrecision,
    ) -> Qkv {
        let s = cfg.shape();
        let [b, t, _] = x.dims();
        let eps = cfg.norm().epsilon;
        let project = |target, x, w, heads| {
            BlockAdapters::project(adapter, target, x, w, precision)
                .reshape([b, t, heads, s.d_head])
                .swap_dims(1, 2)
        };
        let rotate = |x, scale: &Option<Param<Tensor<1>>>| {
            let x = if let Some(scale) = scale {
                rms_norm(x, scale.val(), eps)
            } else {
                x
            };
            rope(x, angles, s.attention.rope_layout)
        };
        Qkv {
            q: rotate(
                project(Projection::Q, x.clone(), &self.attn_q, s.n_q_heads),
                &self.attn_q_norm,
            ),
            k: rotate(
                project(Projection::K, x.clone(), &self.attn_k, s.n_kv_heads),
                &self.attn_k_norm,
            ),
            v: project(Projection::V, x, &self.attn_v, s.n_kv_heads),
        }
    }

    /// Both residual sublayers. Cached execution supplies the complete
    /// projected K/V prefix for this logical application before attention.
    pub(super) fn forward(
        &self,
        state: Tensor<3>,
        input: BlockInput<'_>,
        cache_kv: impl FnOnce(Tensor<4>, Tensor<4>) -> (Tensor<4>, Tensor<4>),
    ) -> BlockOutput {
        let BlockInput {
            cfg,
            angles,
            mask,
            adapter,
            precision,
            capture_attention,
            capture_gates,
        } = input;
        let eps = cfg.norm().epsilon;
        let attn = Sublayer {
            norm: &self.attn_norm,
            norm_gate: self.attn_norm_gate.as_ref(),
            residual_gate: self.attn_residual_gate.as_ref(),
        };
        let (x, attn_write) = attn.read(&state, eps, capture_gates);
        let Qkv { q, k, v } = self.project(x, cfg, angles, adapter, precision);
        let (k, v) = cache_kv(k, v);
        let (attended, attention) = attention(q, k, v, mask, capture_attention, precision);
        let y = BlockAdapters::project(
            adapter,
            Projection::O,
            attended,
            &self.attn_output,
            precision,
        );
        let (state, attention_gate) = attn_write.apply(state, y);

        let ffn = Sublayer {
            norm: &self.ffn_norm,
            norm_gate: self.ffn_norm_gate.as_ref(),
            residual_gate: self.ffn_residual_gate.as_ref(),
        };
        let (x, ffn_write) = ffn.read(&state, eps, capture_gates);
        let (state, mlp_gate) = ffn_write.apply(state, self.mlp(x, adapter, precision));
        BlockOutput {
            state,
            attention,
            attention_gate,
            mlp_gate,
        }
    }

    fn mlp(
        &self,
        normed: Tensor<3>,
        adapter: Option<&BlockAdapters>,
        precision: MatmulPrecision,
    ) -> Tensor<3> {
        // [R03/R04]: ReLU² or SiLU(gate) times the FFN up projection.
        let active = match &self.ffn_gate {
            Some(gate) => {
                let gated = BlockAdapters::project(
                    adapter,
                    Projection::Gate,
                    normed.clone(),
                    gate,
                    precision,
                );
                let up = BlockAdapters::project(
                    adapter,
                    Projection::Up,
                    normed,
                    &self.ffn_up,
                    precision,
                );
                silu(gated) * up
            }
            None => relu(BlockAdapters::project(
                adapter,
                Projection::Up,
                normed,
                &self.ffn_up,
                precision,
            ))
            .square(),
        };
        BlockAdapters::project(adapter, Projection::Down, active, &self.ffn_down, precision)
    }
}
