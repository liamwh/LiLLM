use burn::module::Param;
use burn::prelude::Tensor;

use super::precision::MatmulPrecision;

/// `[B,T,in] @ [out,in]^T`, flattening the two leading axes for Burn matmul.
pub(super) fn linear(x: Tensor<3>, w: &Param<Tensor<2>>) -> Tensor<3> {
    linear_with_precision(x, w, MatmulPrecision::Standard)
}

pub(super) fn linear_with_precision(
    x: Tensor<3>,
    w: &Param<Tensor<2>>,
    precision: MatmulPrecision,
) -> Tensor<3> {
    let [b, t, input] = x.dims();
    let w = w.val();
    let [out, _] = w.dims();
    precision
        .matmul(x.reshape([b * t, input]), w.transpose())
        .reshape([b, t, out])
}
