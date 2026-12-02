use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::Tensor;
use burn::tensor::DType;

use crate::config::{Family, PreNorm};

use super::{Model, ModelError};

#[derive(Clone, Copy)]
pub(super) enum MatmulPrecision {
    Standard,
    Bf16Reference,
}

impl MatmulPrecision {
    pub(super) fn check_bf16_reference(
        model: &Model,
        [batch, time]: [usize; 2],
    ) -> Result<(), ModelError> {
        let cfg = model.config();
        let shape = cfg.shape();
        if cfg.family() != Family::Dense
            || cfg.pre_norm() != PreNorm::Rms
            || cfg.branches().is_some()
            || cfg.ngram_memory().is_some()
            || shape.d_model > 64
            || shape.mlp.hidden > 256
            || shape.n_layers > 4
            || shape.vocab_size > 1024
            || batch > 2
            || time > 8
        {
            return Err(ModelError::Bf16ReferenceBounds);
        }
        if !model.device().supports_dtype(DType::BF16) {
            return Err(ModelError::Bf16ReferenceDevice);
        }
        #[derive(Default)]
        struct NonFp32(bool);
        impl ModuleVisitor for NonFp32 {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0 |= param.val().dtype() != DType::F32;
            }
        }
        let mut non_fp32 = NonFp32::default();
        model.visit(&mut non_fp32);
        if non_fp32.0 {
            return Err(ModelError::Bf16ReferenceMaster);
        }
        Ok(())
    }

    /// In the reference mode compute `f32(bf16(A)) @ f32(bf16(B))`.
    /// Both casts remain tracked. Burn's cast backward restores the source
    /// dtype, so gradients cross the BF16 boundary before reaching FP32
    /// parents. The matmul and its backward products themselves are FP32.
    ///
    /// This is deliberately not native BF16 GEMM: Burn 0.22.1's public
    /// `Tensor::matmul` cannot select the output dtype. CubeCL's
    /// `ops/tensor.rs::float_matmul` uses the left operand's dtype, and Flex's
    /// `ops/matmul.rs::matmul_bf16` narrows even its FP32 dot products to BF16.
    /// Casting the result after either backend loses information.
    pub(super) fn matmul<const D: usize>(self, lhs: Tensor<D>, rhs: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Standard => lhs.matmul(rhs),
            Self::Bf16Reference => lhs
                .cast(DType::BF16)
                .cast(DType::F32)
                .matmul(rhs.cast(DType::BF16).cast(DType::F32)),
        }
    }
}
