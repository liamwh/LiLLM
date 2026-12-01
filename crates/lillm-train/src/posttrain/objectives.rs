use burn::prelude::{Bool, Tensor};
use burn::tensor::{
    DType,
    activation::{log_softmax, softplus},
};
use lillm_core::{loss::sequence_log_probs, model::Model};

use super::{PosttrainError, ResponseBatch};

/// Sum (not mean) of response-target log probabilities, `[B]` [R10].
pub(super) fn sequence_scores(
    model: &Model,
    batch: &ResponseBatch,
    loops: Option<u32>,
) -> Result<Tensor<1>, PosttrainError> {
    let device = model.device();
    let logits = model.forward(batch.forward_on(&device, loops))?.logits;
    let (scores, _) = sequence_log_probs(
        logits,
        batch.targets.clone().to_device(&device),
        batch.mask.clone().to_device(&device),
    )?;
    Ok(scores)
}

/// `-log σ(β ((π+ - π-) - (ref+ - ref-))) = softplus(-β m)` [R10].
/// Burn's thresholded softplus is stable in the large-negative-margin tail.
pub(super) fn preference(relative_margin: Tensor<1>, beta: f64) -> Tensor<1> {
    softplus(relative_margin.mul_scalar(-beta), 1.0)
}

/// Sum `KL(p_teacher^T || p_student^T)` over valid positions of `[B,T,V]`
/// with FP32 log-softmax; the caller applies the `temperature²` factor [R13].
/// Detachment prevents teacher gradients even if an autodiff tensor is supplied.
pub(super) fn distillation(
    student: Tensor<3>,
    teacher: Tensor<3>,
    mask: Tensor<2, Bool>,
    temperature: f64,
) -> Tensor<1> {
    let excluded = mask.bool_not().unsqueeze_dim::<3>(2);
    let softened = |logits: Tensor<3>| {
        log_softmax(
            logits
                .cast(DType::F32)
                .mask_fill(excluded.clone(), 0.0)
                .div_scalar(temperature),
            2,
        )
    };
    let log_p = softened(teacher.set_require_grad(false));
    let log_q = softened(student);
    // Excluded rows have equal uniform distributions and exactly zero KL.
    (log_p.clone().exp() * (log_p - log_q)).sum()
}
