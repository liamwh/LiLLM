use burn::module::{Module, Param};
use burn::prelude::{Bool, Device, Tensor};
use burn::tensor::activation::{relu, silu};
use rand_chacha::ChaCha20Rng;

use crate::config::{Activation, ModelConfig};

use super::attention::attention;
use super::lora::{BlockAdapters, Projection};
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
}

pub(super) struct Qkv {
    pub q: Tensor<4>,
    pub k: Tensor<4>,
    pub v: Tensor<4>,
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
            attn_norm: scale(d),
            attn_q: matrix(d, d, false),
            attn_k: matrix(kv, d, false),
            attn_v: matrix(kv, d, false),
            attn_output: matrix(d, d, true),
            attn_q_norm: s.attention.qk_norm.then(|| scale(s.d_head)),
            attn_k_norm: s.attention.qk_norm.then(|| scale(s.d_head)),
            ffn_norm: scale(d),
            ffn_gate: (s.mlp.activation == Activation::Swiglu).then(|| matrix(f, d, false)),
            ffn_up: matrix(f, d, false),
            ffn_down: matrix(d, f, true),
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

    /// Project `[B,T,d_model]` into `[B,H,T,Dh]`; scale Q/K before RoPE.
    pub(super) fn project(
        &self,
        x: Tensor<3>,
        cfg: &ModelConfig,
        angles: &RopeAngles,
        adapter: Option<&BlockAdapters>,
    ) -> Qkv {
        let s = cfg.shape();
        let [b, t, _] = x.dims();
        let eps = cfg.norm().epsilon;
        let x = rms_norm(x, self.attn_norm.val(), eps);
        let project = |target, x, w, heads| {
            BlockAdapters::project(adapter, target, x, w)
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

    /// Pre-norm residual attention and MLP [R03, R04]. Cache callers supply
    /// the complete logical layer K/V prefix, not only the new projections.
    pub(super) fn finish(
        &self,
        x: Tensor<3>,
        cfg: &ModelConfig,
        qkv: Qkv,
        mask: Tensor<4, Bool>,
        capture: bool,
        adapter: Option<&BlockAdapters>,
    ) -> (Tensor<3>, Option<Tensor<4>>) {
        let (attended, probs) = attention(qkv.q, qkv.k, qkv.v, mask, capture);
        let x = x + BlockAdapters::project(adapter, Projection::O, attended, &self.attn_output);
        let normed = rms_norm(x.clone(), self.ffn_norm.val(), cfg.norm().epsilon);
        // [R03/R04]: ReLU² or SiLU(gate) times the FFN up projection.
        let active = match &self.ffn_gate {
            Some(gate) => {
                let gated = BlockAdapters::project(adapter, Projection::Gate, normed.clone(), gate);
                let up = BlockAdapters::project(adapter, Projection::Up, normed, &self.ffn_up);
                silu(gated) * up
            }
            None => relu(BlockAdapters::project(
                adapter,
                Projection::Up,
                normed,
                &self.ffn_up,
            ))
            .square(),
        };
        let ff = BlockAdapters::project(adapter, Projection::Down, active, &self.ffn_down);
        (x + ff, probs)
    }
}
