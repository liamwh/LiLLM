use burn::prelude::Tensor;
use burn::tensor::DType;

/// `gamma*x/sqrt(mean(x²) + eps)` along the final axis, in F32 [R03, R04].
/// `[D]` scales broadcast across every leading axis (including Q/K heads).
/// Scale each row first so large finite inputs cannot overflow the square sum.
pub(super) fn rms_norm<const R: usize>(x: Tensor<R>, gamma: Tensor<1>, eps: f64) -> Tensor<R> {
    let dtype = x.dtype();
    let x = x.cast(DType::F32);
    // The scale cancels analytically; detaching it avoids differentiating the row maximum.
    let scale = x.clone().detach().abs().max_dim(R - 1).clamp_min(1.0);
    let x = x / scale.clone();
    let eps = scale.recip().mul_scalar(eps.sqrt()).square();
    let inv_rms = (x.clone().square().mean_dim(R - 1) + eps).sqrt().recip();
    (x * inv_rms * gamma.cast(DType::F32).unsqueeze::<R>()).cast(dtype)
}
