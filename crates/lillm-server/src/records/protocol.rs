//! Named pretraining comparisons. A frozen recipe is an arm, not a budget
//! approval. Compare all fields after erasing only the declared intervention.

use std::num::NonZeroU64;

use lillm_core::config::{Family, Injection, ModelConfig, PreNorm, TrainingLoops};
use lillm_core::registry::{count_trainable_parameters, logical_depth};
use lillm_train::config::TrainConfig;
use lillm_train::optim::{MatrixOptimizer, MuonSplit, Orthogonalization, Rate};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::ToSchema;

use crate::errors::{ApiError, ApiResult};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum TrainingProtocol {
    /// Four dense blocks versus four stored Loop blocks applied at R=3.
    RecurrenceParameterMatched,
    /// Eight dense blocks versus the same fixed eight-application Loop.
    RecurrenceDepthMatched,
    /// Equal submitted caps are not equal measured energy. A valid comparison
    /// must establish whole-host metering and this absolute tolerance.
    RecurrenceEnergyMatched {
        #[schema(value_type = u64, minimum = 1)]
        target_wall_joules: NonZeroU64,
        #[schema(value_type = u64, minimum = 1)]
        tolerance_joules: NonZeroU64,
    },
    /// The same Loop with fixed training depth or a sampled depth distribution.
    RecurrenceVariableDepth,
    /// The same Loop with and without fixed prelude reinjection.
    RecurrenceInjection,
    /// Two dense scales with a fixed rational tokens-per-parameter target.
    FixedTpp,
    /// Shuffled fixed-window traversal versus train-only difficulty warmup.
    Curriculum,
    /// Matrix AdamW versus hybrid Muon, with identical non-matrix controls.
    Optimizer,
    /// One optimizer, a full 2×2 matrix LR/decay pilot.
    JointLearningRateDecay,
    /// Identical Muon arithmetic applied per projection versus per Q/K/V head.
    MuonSemanticSplit,
    /// Fixed Newton–Schulz versus Polar Express with the same split and scaling.
    MuonOrthogonalizer,
    /// Fixed-batch RMSNorm versus standalone GatedNorm at one declared LR multiplier.
    GatedNormStress,
    /// Ordinary residual versus widened gated residual, without stacked GatedNorm.
    GatedResidual,
    /// Baseline backbone versus the same backbone with hashed conditional memory.
    ConditionalMemory,
}

impl TrainingProtocol {
    pub(super) fn energy_target(self) -> Option<(u64, u64)> {
        match self {
            Self::RecurrenceEnergyMatched {
                target_wall_joules,
                tolerance_joules,
            } => Some((target_wall_joules.get(), tolerance_joules.get())),
            _ => None,
        }
    }

    pub(super) fn validate(self, recipes: Vec<TrainConfig>, fixed_tpp: bool) -> ApiResult<()> {
        if self
            .energy_target()
            .is_some_and(|(target, tolerance)| tolerance >= target)
        {
            return Err(ApiError::invalid(
                "Energy-match tolerance must be smaller than the positive measured target",
            ));
        }
        if matches!(self, Self::FixedTpp) && !fixed_tpp {
            return Err(ApiError::invalid(
                "The fixed TPP template requires a fixed_tpp target",
            ));
        }
        if matches!(self, Self::JointLearningRateDecay) {
            return joint_rate_decay(recipes);
        }
        let [baseline, mut candidate]: [TrainConfig; 2] = recipes.try_into().map_err(|_| {
            ApiError::invalid(
                "This template requires two ordered recipes, control then intervention",
            )
        })?;
        let model_pair = (&baseline.model, &candidate.model);
        let valid = match self {
            Self::RecurrenceParameterMatched
            | Self::RecurrenceDepthMatched
            | Self::RecurrenceEnergyMatched { .. } => {
                let same =
                    recurrence_controls(model_pair, matches!(self, Self::RecurrenceDepthMatched))?;
                let eval = candidate.validation.as_mut();
                let fixed_eval_depth = eval.is_some_and(|eval| {
                    let fixed = eval.loop_count == Some(3);
                    eval.loop_count = None;
                    fixed
                });
                fixed_eval_depth && same
            }
            Self::RecurrenceVariableDepth => {
                let (Some(a), Some(b)) =
                    (baseline.model.recurrence(), candidate.model.recurrence())
                else {
                    return Err(mismatch());
                };
                matches!(a.training_loops(), TrainingLoops::Fixed { .. })
                    && matches!(b.training_loops(), TrainingLoops::Variable { .. })
                    && identical_models(model_pair, Edit::LoopPolicy)?
            }
            Self::RecurrenceInjection => {
                let (Some(a), Some(b)) =
                    (baseline.model.recurrence(), candidate.model.recurrence())
                else {
                    return Err(mismatch());
                };
                a.injection == Injection::None
                    && b.injection == Injection::Reinject
                    && !b.injection_learned
                    && b.injection_alpha > 0.0
                    && identical_models(model_pair, Edit::Injection)?
            }
            Self::FixedTpp => {
                candidate.limits.max_valid_tokens = baseline.limits.max_valid_tokens;
                baseline.model.family() == Family::Dense
                    && candidate.model.family() == Family::Dense
                    && count(&baseline.model)? != count(&candidate.model)?
                    && identical_models(model_pair, Edit::DenseScale)?
            }
            Self::Curriculum => {
                let (Some(a), Some(mut b)) = (baseline.sampling, candidate.sampling) else {
                    return Err(mismatch());
                };
                let changed = b.curriculum.take().is_some();
                candidate.sampling = Some(b);
                a.fixed_windows && b.fixed_windows && a.curriculum.is_none() && changed
            }
            Self::Optimizer => {
                let changed = matches!(baseline.optimizer.matrix, MatrixOptimizer::AdamW(_))
                    && matches!(candidate.optimizer.matrix, MatrixOptimizer::Muon(_));
                candidate.optimizer.matrix = baseline.optimizer.matrix;
                changed
            }
            Self::MuonSemanticSplit | Self::MuonOrthogonalizer => {
                let (MatrixOptimizer::Muon(a), MatrixOptimizer::Muon(mut b)) =
                    (baseline.optimizer.matrix, candidate.optimizer.matrix)
                else {
                    return Err(mismatch());
                };
                let changed = if matches!(self, Self::MuonSemanticSplit) {
                    let changed = (a.split, b.split) == (MuonSplit::Projection, MuonSplit::Head);
                    b.split = a.split;
                    changed
                } else {
                    let changed = a.orthogonalization == Orthogonalization::NewtonSchulzFixedV1
                        && b.orthogonalization == Orthogonalization::PolarExpressV1;
                    b.orthogonalization = a.orthogonalization;
                    changed
                };
                candidate.optimizer.matrix = MatrixOptimizer::Muon(b);
                changed
            }
            Self::GatedNormStress => {
                baseline.stress.is_some()
                    && baseline.model.pre_norm() == PreNorm::Rms
                    && candidate.model.pre_norm() == PreNorm::Gated
                    && baseline.model.branches().is_none()
                    && candidate.model.branches().is_none()
                    && identical_models(model_pair, Edit::GatedNorm)?
            }
            Self::GatedResidual => {
                baseline.model.pre_norm() == PreNorm::Rms
                    && candidate.model.pre_norm() == PreNorm::Rms
                    && baseline.model.branches().is_none()
                    && candidate.model.branches().is_some()
                    && identical_models(model_pair, Edit::GatedResidual)?
            }
            Self::ConditionalMemory => {
                baseline.model.ngram_memory().is_none()
                    && candidate.model.ngram_memory().is_some()
                    && identical_models(model_pair, Edit::Memory)?
            }
            Self::JointLearningRateDecay => unreachable!("handled above"),
        };
        if !valid {
            return Err(mismatch());
        }
        if !matches!(
            self,
            Self::Optimizer | Self::MuonSemanticSplit | Self::MuonOrthogonalizer | Self::Curriculum
        ) {
            candidate.model = baseline.model.clone();
        }
        shared_recipe(&baseline, &candidate)
    }
}

fn mismatch() -> ApiError {
    ApiError::invalid("Recipes do not match the ordered template or differ in a control field")
}

fn shared_recipe(baseline: &TrainConfig, candidate: &TrainConfig) -> ApiResult<()> {
    if baseline.validation.is_none() || baseline != candidate {
        return Err(mismatch());
    }
    Ok(())
}

fn count(model: &ModelConfig) -> ApiResult<u64> {
    Ok(count_trainable_parameters(model)
        .map_err(ApiError::internal)?
        .get())
}

fn recurrence_controls(
    pair @ (dense, recurrent): (&ModelConfig, &ModelConfig),
    depth_matched: bool,
) -> ApiResult<bool> {
    let Some(loops) = recurrent.recurrence() else {
        return Ok(false);
    };
    if dense.family() != Family::Dense
        || recurrent.family() != Family::Loop
        || (loops.prelude_layers, loops.core_layers, loops.coda_layers) != (1, 2, 1)
        || loops.training_loops() != (TrainingLoops::Fixed { train_loops: 3 })
        || loops.injection != Injection::None
        || dense.shape().n_layers != if depth_matched { 8 } else { 4 }
        || !identical_models(pair, Edit::DenseLoop)?
    {
        return Ok(false);
    }
    if depth_matched {
        Ok(logical_depth(dense) == logical_depth(recurrent) && count(dense)? > count(recurrent)?)
    } else {
        Ok(count(dense)? == count(recurrent)?)
    }
}

#[derive(Clone, Copy)]
enum Edit {
    DenseLoop,
    LoopPolicy,
    Injection,
    DenseScale,
    GatedNorm,
    GatedResidual,
    Memory,
}

fn identical_models((left, right): (&ModelConfig, &ModelConfig), edit: Edit) -> ApiResult<bool> {
    fn erase(value: &mut Value, fields: &[&str]) {
        if let Some(fields_map) = value.as_object_mut() {
            for field in fields {
                fields_map.remove(*field);
            }
        }
    }
    let mut left = serde_json::to_value(left).map_err(ApiError::internal)?;
    let mut right = serde_json::to_value(right).map_err(ApiError::internal)?;
    for value in [&mut left, &mut right] {
        match edit {
            Edit::DenseLoop => {
                erase(value, &["family", "loop"]);
                erase(&mut value["shape"], &["n_layers"]);
            }
            Edit::LoopPolicy => erase(&mut value["loop"], &["train_loops", "variable_loops"]),
            Edit::Injection => erase(
                &mut value["loop"],
                &["injection", "injection_alpha", "injection_learned"],
            ),
            Edit::DenseScale => {
                erase(&mut value["shape"]["mlp"], &["hidden"]);
                erase(
                    &mut value["shape"],
                    &["n_layers", "d_model", "n_q_heads", "n_kv_heads", "d_head"],
                );
            }
            Edit::GatedNorm => erase(value, &["pre_norm", "gate_rank"]),
            Edit::GatedResidual => erase(value, &["residual", "branches", "gate_rank"]),
            Edit::Memory => erase(value, &["ngram_memory", "ngram"]),
        }
    }
    Ok(left == right)
}

fn matrix_rate(optimizer: &mut MatrixOptimizer) -> &mut Rate {
    match optimizer {
        MatrixOptimizer::AdamW(matrix) => &mut matrix.rate,
        MatrixOptimizer::Muon(matrix) => &mut matrix.rate,
    }
}

fn joint_rate_decay(mut recipes: Vec<TrainConfig>) -> ApiResult<()> {
    if recipes.len() != 4 {
        return Err(ApiError::invalid(
            "Joint LR/decay requires all four cells of a 2×2 pilot",
        ));
    }
    let nominal = *matrix_rate(&mut recipes[0].optimizer.matrix);
    let mut cells = Vec::with_capacity(4);
    for recipe in &mut recipes {
        let rate = std::mem::replace(matrix_rate(&mut recipe.optimizer.matrix), nominal);
        let cell = (rate.peak_lr, rate.peak_decay);
        if cells.contains(&cell) {
            return Err(mismatch());
        }
        cells.push(cell);
    }
    let lrs = cells
        .iter()
        .filter(|(lr, _)| *lr == nominal.peak_lr)
        .count();
    let decays = cells
        .iter()
        .filter(|(_, decay)| *decay == nominal.peak_decay)
        .count();
    if lrs != 2 || decays != 2 {
        return Err(mismatch());
    }
    let alternative_lr = cells
        .iter()
        .find(|(lr, _)| *lr != nominal.peak_lr)
        .ok_or_else(mismatch)?
        .0;
    let alternative_decay = cells
        .iter()
        .find(|(_, decay)| *decay != nominal.peak_decay)
        .ok_or_else(mismatch)?
        .1;
    if cells.iter().any(|&(lr, decay)| {
        (lr != nominal.peak_lr && lr != alternative_lr)
            || (decay != nominal.peak_decay && decay != alternative_decay)
    }) {
        return Err(mismatch());
    }
    for recipe in &recipes[1..] {
        shared_recipe(&recipes[0], recipe)?;
    }
    Ok(())
}
