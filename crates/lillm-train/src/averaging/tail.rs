use std::collections::{HashMap, HashSet};
use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::{Device, Tensor};
use burn::tensor::{DType, TensorData};

use super::{
    AveragingError, CheckpointSource, DerivedProvenance, DerivedWeights, WeightVariant,
    WeightedCheckpoint, source_error,
};
use crate::checkpoint::{self, Manifest};
use crate::config::Precision;
use crate::pretrain::CallbackError;

/// Form an inference-only decoder from a strictly increasing list of committed
/// steps from one run, stage and recipe. `None` assigns uniform weights;
/// explicit weights must be finite and nonnegative with positive total mass.
/// Only one input at a time feeds the FP64 sum, in caller-specified order.
/// Optimiser tensors and sampler state are never loaded into the average.
pub fn average_checkpoints<P: AsRef<Path>>(
    paths: &[P],
    weights: Option<&[f64]>,
    device: &Device,
) -> Result<DerivedWeights, AveragingError> {
    average_checkpoints_with_permit(paths, weights, device, |_| Ok(()))
}

/// Recheck the caller's compute/I/O permit immediately before each source load.
/// A denied permit drops all intermediate weights without publishing any model.
#[tracing::instrument(level = "debug", skip_all, fields(sources = paths.len()), err)]
pub fn average_checkpoints_with_permit<P: AsRef<Path>>(
    paths: &[P],
    weights: Option<&[f64]>,
    device: &Device,
    mut permit: impl FnMut(&Path) -> Result<(), CallbackError>,
) -> Result<DerivedWeights, AveragingError> {
    let weights = normalise(paths.len(), weights)?;
    let device = device.clone().without_autodiff();
    let (first, rest) = paths
        .split_first()
        .ok_or(AveragingError::Invalid("empty source set"))?;
    let first = first.as_ref();
    let host = Device::flex();
    permit(first).map_err(AveragingError::Permit)?;
    let (mut model, reference) =
        checkpoint::load_model(first, if rest.is_empty() { &device } else { &host })?;
    if reference.metadata.precision != Precision::F32 {
        return Err(source_error(
            first,
            "source does not use native FP32 weights",
        ));
    }
    let first_source = CheckpointSource::new(first, &reference)?;
    let mut sources = Vec::with_capacity(paths.len());
    sources.push(WeightedCheckpoint {
        checkpoint: first_source,
        weight: weights[0],
    });
    if !rest.is_empty() {
        let mut sums = Sums::default();
        sums.feed(&model, weights[0], true)?;
        let mut ids = HashSet::with_capacity(paths.len());
        ids.insert(first_source.checkpoint_id);
        let mut previous = first_source;
        for (path, &weight) in rest.iter().zip(&weights[1..]) {
            let path = path.as_ref();
            // Release the prior input and reuse the last verified decoder as the
            // shape and identity template when moving the final sum to the device.
            drop(model);
            permit(path).map_err(AveragingError::Permit)?;
            let (next, manifest) = checkpoint::load_model(path, &host)?;
            let source = CheckpointSource::new(path, &manifest)?;
            compatible(path, &reference, &manifest, previous, source)?;
            if !ids.insert(source.checkpoint_id) {
                return Err(source_error(path, "duplicate checkpoint ID"));
            }
            // A zero coefficient still requires a fully verified source.
            if weight != 0.0 {
                sums.feed(&next, weight, false)?;
            }
            sources.push(WeightedCheckpoint {
                checkpoint: source,
                weight,
            });
            previous = source;
            model = next;
        }
        let mut restore = Restore {
            sums: sums.tensors,
            device: &device,
            invalid: false,
        };
        model = model.map(&mut restore);
        if restore.invalid || !restore.sums.is_empty() {
            return Err(AveragingError::Invalid(
                "invalid averaged tensor inventory or value",
            ));
        }
    }
    Ok(DerivedWeights {
        model,
        provenance: DerivedProvenance::new(&reference, WeightVariant::Tail { sources }),
    })
}

fn compatible(
    path: &Path,
    reference: &Manifest,
    candidate: &Manifest,
    previous: CheckpointSource,
    source: CheckpointSource,
) -> Result<(), AveragingError> {
    let expected = &reference.metadata;
    let actual = &candidate.metadata;
    let same_attempt = previous.lineage.attempt == source.lineage.attempt;
    if actual.lineage.run_id != expected.lineage.run_id
        || actual.lineage.parent != expected.lineage.parent
        || actual.stage != expected.stage
        || source.lineage.attempt < previous.lineage.attempt
        || (same_attempt && previous.lineage.job_id != source.lineage.job_id)
        || source.step <= previous.step
    {
        return Err(source_error(
            path,
            "run, parent, stage, attempt or checkpoint order",
        ));
    }
    if actual.recipe_digest != expected.recipe_digest || actual.data != expected.data {
        return Err(source_error(
            path,
            "recipe, seed, data or tokenizer provenance",
        ));
    }
    if actual.model != expected.model
        || candidate.architecture_digest != reference.architecture_digest
        || actual.precision != expected.precision
    {
        return Err(source_error(path, "architecture or precision"));
    }
    if candidate.parameters != reference.parameters
        || candidate.merged_parameters != reference.merged_parameters
        || candidate.muon_layout != reference.muon_layout
        || candidate.optimizer != reference.optimizer
    {
        return Err(source_error(
            path,
            "parameter identities, shapes, aliases or training layout",
        ));
    }
    Ok(())
}

/// Divide by the largest coefficient before summing to prevent overflow for
/// explicit weights anywhere in the finite FP64 range.
fn normalise(count: usize, weights: Option<&[f64]>) -> Result<Vec<f64>, AveragingError> {
    if count == 0 {
        return Err(AveragingError::Invalid("empty source set"));
    }
    let Some(weights) = weights else {
        return Ok(vec![1.0 / count as f64; count]);
    };
    if weights.len() != count || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(AveragingError::Invalid(
            "invalid explicit checkpoint weights",
        ));
    }
    let max = weights.iter().copied().fold(0.0, f64::max);
    if max == 0.0 {
        return Err(AveragingError::Invalid(
            "checkpoint weights have no positive mass",
        ));
    }
    let total: f64 = weights.iter().map(|w| w / max).sum();
    let ratios: Vec<_> = weights.iter().map(|w| (w / max) / total).collect();
    if weights
        .iter()
        .zip(&ratios)
        .any(|(&w, &ratio)| w > 0.0 && ratio == 0.0)
    {
        return Err(AveragingError::Invalid(
            "positive checkpoint weight underflows after normalisation",
        ));
    }
    Ok(ratios)
}

#[derive(Default)]
struct Sums {
    tensors: HashMap<ParamId, Vec<f64>>,
    coefficient: f64,
    seen: usize,
    first: bool,
    invalid: bool,
}

impl Sums {
    fn feed(
        &mut self,
        model: &lillm_core::model::Model,
        coefficient: f64,
        first: bool,
    ) -> Result<(), AveragingError> {
        self.coefficient = coefficient;
        self.seen = 0;
        self.first = first;
        model.visit(self);
        if self.invalid || self.seen == 0 || self.seen != self.tensors.len() {
            return Err(AveragingError::Invalid(
                "invalid source tensor inventory or value",
            ));
        }
        Ok(())
    }
}

impl ModuleVisitor for Sums {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.invalid {
            return;
        }
        let data = param.val().into_data();
        let Ok(values) = data.as_slice::<f32>() else {
            self.invalid = true;
            return;
        };
        if data.dtype() != DType::F32 || values.iter().any(|v| !v.is_finite()) {
            self.invalid = true;
            return;
        }
        self.seen += 1;
        if self.first {
            self.invalid = self
                .tensors
                .insert(
                    param.id,
                    values
                        .iter()
                        .map(|&v| self.coefficient * f64::from(v))
                        .collect(),
                )
                .is_some();
        } else if let Some(sum) = self
            .tensors
            .get_mut(&param.id)
            .filter(|sum| sum.len() == values.len())
        {
            for (sum, &value) in sum.iter_mut().zip(values) {
                *sum = self.coefficient.mul_add(f64::from(value), *sum);
            }
        } else {
            self.invalid = true;
        }
    }
}

struct Restore<'a> {
    sums: HashMap<ParamId, Vec<f64>>,
    device: &'a Device,
    invalid: bool,
}

impl ModuleMapper for Restore<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(sum) = self.sums.remove(&param.id) else {
            self.invalid = true;
            return param;
        };
        param.map(|current| {
            let shape = current.dims();
            let values: Vec<_> = sum.into_iter().map(|x| x as f32).collect();
            if values.len() != shape.iter().product::<usize>()
                || values.iter().any(|v| !v.is_finite())
            {
                self.invalid = true;
                return current;
            }
            Tensor::from_data(TensorData::new(values, shape), self.device)
        })
    }
}
