//! FP32 next-token and per-sequence losses.

use burn::prelude::{Bool, Int, Tensor};
use burn::tensor::{DType, activation::log_softmax};
use thiserror::Error;

/// Invalid loss input.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum LossError {
    /// Shapes must be `[B,T,V]`, `[B,T]` and `[B,T]`, with positive axes.
    #[error("loss shapes must be nonempty [B,T,V], [B,T] and [B,T]")]
    Shape,
    /// The tensors are not on the same device.
    #[error("loss tensors must share a device")]
    Device,
    /// At least one selected target is negative or outside the vocabulary.
    #[error("a selected target is outside the vocabulary")]
    TargetOutOfRange,
    /// No selected target can contribute to the mean.
    #[error("loss mask selects no targets")]
    NoValidTargets,
}

/// Negative log likelihood and its exact normaliser.
#[derive(Debug)]
pub struct CeOutput {
    /// Mean NLL over selected targets, `[1]`.
    pub loss: Tensor<1>,
    /// Sum of the selected NLLs, `[1]`.
    pub sum_nll: Tensor<1>,
    /// Number of selected targets.
    pub n_valid: u64,
}

/// Compute `-sum(mask * log_softmax(logits)[target])/sum(mask)` in F32.
///
/// A masked target need not be a vocabulary ID. Read back only scalar counts
/// and whether an invalid unmasked target exists. [R03, R26]
pub fn masked_cross_entropy(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2, Bool>,
) -> Result<CeOutput, LossError> {
    let (selected, counts) = selected_log_probs(logits, targets, loss_mask)?;
    let n_valid = counts.sum().into_scalar::<i64>() as u64;
    if n_valid == 0 {
        return Err(LossError::NoValidTargets);
    }
    let sum_nll = -selected.sum();
    Ok(CeOutput {
        loss: sum_nll.clone().div_scalar(n_valid as f64),
        sum_nll,
        n_valid,
    })
}

/// Compute F32 summed selected log probabilities and selected counts of shape
/// `[B]`. Empty sequences contribute zero to both outputs.
pub fn sequence_log_probs(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    mask: Tensor<2, Bool>,
) -> Result<(Tensor<1>, Tensor<1>), LossError> {
    let (selected, counts) = selected_log_probs(logits, targets, mask)?;
    Ok((
        selected.sum_dim(1).squeeze_dim::<1>(1),
        counts.float().cast(DType::F32),
    ))
}

fn selected_log_probs(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    mask: Tensor<2, Bool>,
) -> Result<(Tensor<2>, Tensor<1, Int>), LossError> {
    let [b, t, v] = logits.dims();
    if b == 0
        || t == 0
        || v == 0
        || v > i32::MAX as usize
        || targets.dims() != [b, t]
        || mask.dims() != [b, t]
    {
        return Err(LossError::Shape);
    }
    if logits.device() != targets.device() || logits.device() != mask.device() {
        return Err(LossError::Device);
    }
    let invalid = targets
        .clone()
        .lower_elem(0)
        .bool_or(targets.clone().greater_equal_elem(v as i32));
    if invalid.bool_and(mask.clone()).any().into_scalar::<bool>() {
        return Err(LossError::TargetOutOfRange);
    }
    let excluded = mask.clone().bool_not();
    let indices = targets.mask_fill(excluded.clone(), 0).unsqueeze_dim::<3>(2);
    let excluded_logits = excluded.clone().unsqueeze_dim::<3>(2);
    let selected = log_softmax(logits.cast(DType::F32).mask_fill(excluded_logits, 0.0), 2)
        .gather(2, indices)
        .squeeze_dim::<2>(2)
        .mask_fill(excluded, 0.0);
    let counts = mask.int().cast(DType::I64).sum_dim(1).squeeze_dim::<1>(1);
    Ok((selected, counts))
}
