use burn::prelude::{Bool, Int, Tensor};
use burn::tensor::DType;

use super::precision::MatmulPrecision;

/// Full or cached causal mask `[1,1,T_new,T_total]`. Physical token order
/// enforces causality even when rotary positions reset in packed data.
pub(super) fn causal_mask(mask: Tensor<4, Bool>, start: usize, new: usize) -> Tensor<4, Bool> {
    if new == 1 {
        return mask;
    }
    let device = mask.device();
    let total = start + new;
    let query =
        Tensor::<1, Int>::arange(start as i64..total as i64, &device).reshape([1, 1, new, 1]);
    let key = Tensor::<1, Int>::arange(0..total as i64, &device).reshape([1, 1, 1, total]);
    mask.bool_and(key.lower_equal(query))
}

/// `softmax(Q K^T / sqrt(D)) V` with a true-is-allowed mask [R03, R04].
/// Q is grouped as `[B,Hkv,G*Tq,D]` so K/V remain `[B,Hkv,Tk,D]` without
/// broadcasting or repeating storage. Mask and softmax see `[B,Hkv,G,Tq,Tk]`.
/// Empty rows have zero probability instead of `softmax(-inf,...,-inf)`.
pub(super) fn attention(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    mask: Tensor<4, Bool>,
    capture: bool,
    precision: MatmulPrecision,
) -> (Tensor<3>, Option<Tensor<4>>) {
    let [b, hq, tq, d] = q.dims();
    let [_, hk, tk, _] = k.dims();
    let g = hq / hk;
    let dtype = v.dtype();
    let scores = precision
        .matmul(q.reshape([b, hk, g * tq, d]), k.transpose())
        .cast(DType::F32)
        .div_scalar((d as f64).sqrt())
        .reshape([b, hk, g, tq, tk]);
    let excluded = mask.unsqueeze_dim::<5>(2).bool_not();
    let empty = excluded.clone().all_dim(4);
    let masked = scores.mask_fill(excluded, f32::NEG_INFINITY);
    let max = masked.clone().max_dim(4).mask_fill(empty.clone(), 0.0);
    let exps = (masked - max).exp();
    let denom = exps.clone().sum_dim(4).mask_fill(empty.clone(), 1.0);
    let probs = exps / denom;
    let captured = capture.then(|| probs.clone().reshape([b, hq, tq, tk]));
    let output = precision
        .matmul(probs.cast(dtype).reshape([b, hk, g * tq, tk]), v)
        .reshape([b, hq, tq, d])
        .swap_dims(1, 2)
        .reshape([b, tq, hq * d])
        .mask_fill(empty.reshape([b, tq, 1]), 0.0);
    (output, captured)
}
