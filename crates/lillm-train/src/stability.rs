//! FP32 gradient accumulation and global clipping over unique parameters.

use std::collections::HashSet;

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::Tensor;
use burn::tensor::DType;

use crate::optim::OptimError;

/// Global gradient norm on the token-average gradient, before clipping.
#[derive(Clone, Copy, Debug)]
pub struct GradientStats {
    /// `sqrt(sum_i ||g_i / N||²)` over unique parameter tensors.
    pub norm_before_clip: f64,
    /// The common multiplier applied to that average gradient.
    pub clip_factor: f64,
}

/// Merge the backward result for one summed micro-batch loss into the update
/// accumulator. No division occurs here; the final real token count belongs
/// to the update, not to an individual micro-batch.
pub fn accumulate<M: Module>(
    model: &M,
    accumulator: &mut GradientsParams,
    mut batch: GradientsParams,
) -> Result<(), OptimError> {
    transform_gradients(model, &mut batch, accumulator, |gradient, old| {
        let gradient = gradient.cast(DType::F32);
        match old {
            Some(sum) => sum + gradient,
            None => gradient,
        }
    })
}

// Rust does not have closures generic over a const rank; flatten here and
// restore Burn's rank at the visitor boundary to share the validation pass.
fn transform_gradients<M: Module>(
    model: &M,
    gradients: &mut GradientsParams,
    output: &mut GradientsParams,
    visit: impl FnMut(Tensor<1>, Option<Tensor<1>>) -> Tensor<1>,
) -> Result<(), OptimError> {
    struct Walk<'a, F> {
        incoming: &'a mut GradientsParams,
        output: &'a mut GradientsParams,
        seen: HashSet<ParamId>,
        error: Option<OptimError>,
        visit: F,
    }
    impl<F: FnMut(Tensor<1>, Option<Tensor<1>>) -> Tensor<1>> ModuleVisitor for Walk<'_, F> {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if self.error.is_some() || !self.seen.insert(parameter.id) {
                return;
            }
            let Some(gradient) = self.incoming.remove::<D>(parameter.id) else {
                return;
            };
            let value = parameter.val();
            let shape = value.dims();
            let gradient = gradient.inner();
            if !value.is_require_grad()
                || gradient.dims() != shape
                || value.device().without_autodiff() != gradient.device()
            {
                self.error = Some(OptimError::Gradient(parameter.id.to_string()));
                return;
            }
            let flat = [shape.iter().product::<usize>()];
            let old = self
                .output
                .remove::<D>(parameter.id)
                .map(|t| t.reshape(flat));
            let next = (self.visit)(gradient.reshape(flat), old);
            self.output.register(parameter.id, next.reshape(shape));
        }
    }
    let mut walk = Walk {
        incoming: gradients,
        output,
        seen: HashSet::new(),
        error: None,
        visit,
    };
    model.visit(&mut walk);
    if let Some(error) = walk.error {
        return Err(error);
    }
    if !walk.incoming.is_empty() {
        return Err(OptimError::Gradient(
            "unknown parameter in gradient collection".into(),
        ));
    }
    Ok(())
}

fn walk<M: Module>(
    model: &M,
    gradients: &mut GradientsParams,
    mut visit: impl FnMut(Tensor<1>) -> Tensor<1>,
) -> Result<(), OptimError> {
    let mut incoming = std::mem::take(gradients);
    transform_gradients(model, &mut incoming, gradients, |gradient, _| {
        visit(gradient)
    })
}

/// Divide once by the valid token count and clip the resulting global norm.
/// Nonfinite gradients or a nonfinite squared-norm reduction fail the update.
pub fn clip<M: Module>(
    model: &M,
    gradients: &mut GradientsParams,
    valid_tokens: u64,
    max_norm: f64,
) -> Result<GradientStats, OptimError> {
    if valid_tokens == 0 || !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(OptimError::Config(
            "clipping requires positive tokens and finite positive maximum norm",
        ));
    }
    let mut sum_squares = None;
    walk(model, gradients, |gradient| {
        let gradient = gradient.cast(DType::F32) / valid_tokens as f64;
        let squares = gradient.clone().square().sum();
        sum_squares = Some(match sum_squares.take() {
            Some(sum) => sum + squares,
            None => squares,
        });
        gradient
    })?;
    let norm = sum_squares
        .ok_or_else(|| OptimError::Gradient("update has no gradients".into()))?
        .into_scalar::<f32>();
    if !norm.is_finite() {
        return Err(OptimError::Nonfinite("gradient norm"));
    }
    let norm = f64::from(norm).sqrt();
    let factor = (max_norm / (norm + 1e-12)).min(1.0);
    if factor < 1.0 {
        walk(model, gradients, |gradient| gradient * factor)?;
    }
    Ok(GradientStats {
        norm_before_clip: norm,
        clip_factor: factor,
    })
}
