use burn::prelude::{Int, Tensor};
use burn::tensor::{DType, FloatDType};

use crate::config::RopeLayout;

/// F32 `cos` and `sin` of `pos*base^(-2i/D)`, `[B,1,T,D/2]` [R04].
/// A forward pass builds this pair once and shares it across all Q/K projections.
pub(super) struct RopeAngles {
    cos: Tensor<4>,
    sin: Tensor<4>,
}

impl RopeAngles {
    pub(super) fn new(positions: Tensor<2, Int>, d: usize, base: f64) -> Self {
        let [b, t] = positions.dims();
        let n = d / 2;
        let freq = Tensor::<1, Int>::arange(0..n as i64, &positions.device())
            .cast(FloatDType::F32)
            .mul_scalar(-base.ln() / n as f64)
            .exp()
            .reshape([1, 1, 1, n]);
        let angles = positions.cast(FloatDType::F32).reshape([b, 1, t, 1]) * freq;
        Self {
            cos: angles.clone().cos(),
            sin: angles.sin(),
        }
    }
}

/// Rotate `[B,H,T,D]` by `[B,1,T,D/2]` angles. Adjacent pairs are `(2i,2i+1)`;
/// Qwen/NeoX split-half pairs are `(i,i+D/2)`. Both use `(a cos-b sin,a sin+b cos)`.
pub(super) fn rope(x: Tensor<4>, angles: &RopeAngles, layout: RopeLayout) -> Tensor<4> {
    let [b, h, t, d] = x.dims();
    let dtype = x.dtype();
    let x = x.cast(DType::F32);
    let n = d / 2;
    let (a, b_part) = match layout {
        RopeLayout::Adjacent => {
            let pairs = x.reshape([b, h, t, n, 2]);
            (
                pairs.clone().narrow(4, 0, 1).squeeze_dim::<4>(4),
                pairs.narrow(4, 1, 1).squeeze_dim::<4>(4),
            )
        }
        RopeLayout::SplitHalf => (x.clone().narrow(3, 0, n), x.narrow(3, n, n)),
    };
    let a_rot = a.clone() * angles.cos.clone() - b_part.clone() * angles.sin.clone();
    let b_rot = a * angles.sin.clone() + b_part * angles.cos.clone();
    match layout {
        RopeLayout::Adjacent => Tensor::stack::<5>(vec![a_rot, b_rot], 4).reshape([b, h, t, d]),
        RopeLayout::SplitHalf => Tensor::cat(vec![a_rot, b_rot], 3),
    }
    .cast(dtype)
}
