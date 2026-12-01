use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::time::{Duration, Instant};

use burn::prelude::Device;
use burn::tensor::{DType, TensorData};
use lillm_core::model::Model;
use lillm_core::registry::ParamSpec;
use lillm_data::units::TokenCount;
use safetensors::tensor::{self, Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};

use super::{PackedWeights, Precision};
use crate::bundle::{VerifiedBundle, restore_weights};
use crate::export_support::{
    ExportError, MAX_METADATA, MAX_WEIGHTS, Prefix, commit, digest, invalid, io, read_bounded,
    stage, write_json,
};

const FORMAT: &str = "lillm.ptq.v1";
const MANIFEST: &str = "manifest.json";
const WEIGHTS: &str = "packed.safetensors";
const SCALE_SUFFIX: &str = ".ptq_scale";

/// Held-out next-token metrics with natural-log cross-entropy and common bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LossReport {
    /// Sum over all scored targets, including EOS if present.
    pub nll: f64,
    /// Number of scored targets.
    pub tokens: TokenCount,
    /// Raw text bytes of the targets (control tokens contribute no bytes).
    pub text_bytes: u64,
    /// `nll / tokens` in nats per target.
    pub cross_entropy: f64,
    /// `exp(cross_entropy)` when representable.
    pub perplexity: Option<f64>,
    /// `nll / (text_bytes * ln(2))` for tokenizer-independent comparison.
    pub bits_per_byte: f64,
    /// Elapsed host time over the full-prefix evaluation, not a steady-state benchmark.
    pub elapsed: Duration,
}

/// The exact model, packed tensor contract and evaluation paired at publication.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    format: String,
    /// Complete source bundle manifest digest. The same bundle is required to load.
    pub source_bundle_sha256: String,
    /// Packing order, code range and scale algorithm are fixed by format version.
    pub precision: Precision,
    /// Original matrix name and shape. All other parameters are stored as FP32.
    pub quantised_matrices: BTreeMap<String, [usize; 2]>,
    /// SHA-256 of `packed.safetensors`.
    pub weights_sha256: String,
    /// Actual packed SafeTensors file length including headers and scales.
    pub weights_bytes: u64,
    /// Actual original SafeTensors file length including headers.
    pub source_weights_bytes: u64,
    /// Fixed runtime recurrence count used for both evaluations.
    pub loop_count: Option<u32>,
    /// Original FP32 baseline.
    pub baseline: LossReport,
    /// Restored from packed storage and evaluated on the same tokens/bytes.
    pub quantised: LossReport,
}

/// A packed model snapshot bound to its verified FP32 source; the tokenizer,
/// layout and tied parameter aliases remain exactly those of that source.
pub struct QuantisedModel<'a> {
    source: &'a VerifiedBundle,
    manifest: Manifest,
    weights: Vec<u8>,
}

impl<'a> QuantisedModel<'a> {
    /// Check the source binding, inventory, original shapes, types and digest.
    pub fn open(path: impl AsRef<Path>, source: &'a VerifiedBundle) -> Result<Self, ExportError> {
        let path = path.as_ref();
        let manifest: Manifest =
            serde_json::from_slice(&read_bounded(&path.join(MANIFEST), MAX_METADATA)?)?;
        let weights = read_bounded(&path.join(WEIGHTS), MAX_WEIGHTS)?;
        if manifest.format != FORMAT
            || manifest.source_bundle_sha256 != source.digest()
            || manifest.quantised_matrices != matrix_shapes(source.layout())
            || manifest.weights_sha256 != digest(&weights)
            || manifest.weights_bytes != weights.len() as u64
            || manifest.baseline.tokens != manifest.quantised.tokens
            || manifest.baseline.text_bytes != manifest.quantised.text_bytes
        {
            return Err(invalid(
                "PTQ provenance, tensor inventory, evaluation or weight digest mismatch",
            ));
        }
        decode_weights(&weights, source.layout(), &manifest)?;
        Ok(Self {
            source,
            manifest,
            weights,
        })
    }

    /// Verified metadata and held-out comparisons.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Restore the FP32 matrix graph. INT4/INT8 only describes storage.
    pub fn load_model(&self, device: &Device) -> Result<Model, ExportError> {
        let data = decode_weights(&self.weights, self.source.layout(), &self.manifest)?;
        restore_weights(self.source.config(), device, data)
    }
}

fn matrix_shapes(layout: &[ParamSpec]) -> BTreeMap<String, [usize; 2]> {
    layout
        .iter()
        .filter_map(|spec| match spec.shape.as_slice() {
            &[rows, columns] => Some((spec.name.clone(), [rows, columns])),
            _ => None,
        })
        .collect()
}

/// Publish a separate versioned PTQ directory, no replacement of existing
/// output. Both evaluations use identical held-out token IDs and raw bytes;
/// each input is one independent sequence scored after its first token.
/// Pass a dataset fixed before calibration/tuning, not training documents.
/// Calibrate from the model weights only. No tokenizer or model is retrained.
pub fn publish(
    destination: impl AsRef<Path>,
    source: &VerifiedBundle,
    precision: Precision,
    held_out: &[Vec<u16>],
    loop_count: Option<u32>,
) -> Result<Manifest, ExportError> {
    let destination = destination.as_ref();
    let stage = stage(destination)?;
    let path = stage.path().join(WEIGHTS);
    let tensors = source.tensors()?;
    let quantised_matrices = matrix_shapes(source.layout());
    let mut packed = Vec::with_capacity(quantised_matrices.len());
    for (name, &shape) in &quantised_matrices {
        let view = tensors.tensor(name)?;
        let values = read_f32(&view);
        let weights = PackedWeights::pack(shape, &values, precision)
            .map_err(|error| invalid(error.to_string()))?;
        let scale = weights.scale().to_le_bytes();
        packed.push((name, weights, scale));
    }
    let dtype = match precision {
        Precision::Int4 => Dtype::U8,
        Precision::Int8 => Dtype::I8,
    };
    let mut views = Vec::with_capacity(source.layout().len() + packed.len());
    for spec in source.layout() {
        if !quantised_matrices.contains_key(&spec.name) {
            views.push((spec.name.clone(), tensors.tensor(&spec.name)?));
        }
    }
    for (name, matrix, scale) in &packed {
        views.push((
            (*name).clone(),
            TensorView::new(dtype, vec![matrix.codes().len()], matrix.codes())?,
        ));
        views.push((
            format!("{name}{SCALE_SUFFIX}"),
            TensorView::new(Dtype::F64, vec![1], scale)?,
        ));
    }
    tensor::serialize_to_file(views, None, &path)?;
    File::open(&path)
        .and_then(|f| f.sync_all())
        .map_err(io(&path))?;
    let weights = read_bounded(&path, MAX_WEIGHTS)?;
    let device = Device::flex();
    let before = source.load_model(&device)?;
    let baseline = evaluate(&before, source, &device, held_out, loop_count)?;
    drop(before);
    let data = unpack_tensors(
        SafeTensors::deserialize(&weights)?,
        source.layout(),
        precision,
    )?;
    let restored = restore_weights(source.config(), &device, data)?;
    let quantised = evaluate(&restored, source, &device, held_out, loop_count)?;
    let manifest = Manifest {
        format: FORMAT.into(),
        source_bundle_sha256: source.digest().into(),
        precision,
        quantised_matrices,
        weights_sha256: digest(&weights),
        weights_bytes: weights.len() as u64,
        source_weights_bytes: source.weights_bytes() as u64,
        loop_count,
        baseline,
        quantised,
    };
    write_json(&stage.path().join(MANIFEST), &manifest)?;
    commit(stage, destination)?;
    Ok(manifest)
}

fn decode_weights(
    bytes: &[u8],
    layout: &[ParamSpec],
    manifest: &Manifest,
) -> Result<BTreeMap<String, TensorData>, ExportError> {
    unpack_tensors(SafeTensors::deserialize(bytes)?, layout, manifest.precision)
}

fn unpack_tensors(
    tensors: SafeTensors<'_>,
    layout: &[ParamSpec],
    precision: Precision,
) -> Result<BTreeMap<String, TensorData>, ExportError> {
    let extras = layout.iter().filter(|spec| spec.shape.len() == 2).count();
    if tensors.len() != layout.len() + extras {
        return Err(invalid(
            "packed SafeTensors inventory length does not match model",
        ));
    }
    let dtype = match precision {
        Precision::Int4 => Dtype::U8,
        Precision::Int8 => Dtype::I8,
    };
    let mut data = BTreeMap::new();
    for spec in layout {
        let view = tensors.tensor(&spec.name)?;
        let values = if let &[rows, columns] = spec.shape.as_slice() {
            let scale = tensors.tensor(&format!("{}{SCALE_SUFFIX}", spec.name))?;
            if view.dtype() != dtype
                || view.shape() != [precision.packed_len(rows * columns)]
                || scale.dtype() != Dtype::F64
                || scale.shape() != [1]
            {
                return Err(invalid(format!(
                    "wrong packed dtype or shape for {}",
                    spec.name
                )));
            }
            let scale = <[u8; 8]>::try_from(scale.data())
                .map(f64::from_le_bytes)
                .map_err(|_| invalid("invalid PTQ scale width"))?;
            PackedWeights::from_codes([rows, columns], precision, scale, view.data().to_vec())
                .map_err(|error| invalid(format!("{}: {error}", spec.name)))?
                .unpack()
        } else {
            if view.dtype() != Dtype::F32 || view.shape() != spec.shape {
                return Err(invalid(format!(
                    "wrong FP32 dtype or shape for {}",
                    spec.name
                )));
            }
            let values = read_f32(&view);
            if values.iter().any(|value| !value.is_finite()) {
                return Err(invalid("nonfinite FP32 parameter"));
            }
            values
        };
        let bytes = values.into_iter().flat_map(f32::to_ne_bytes).collect();
        data.insert(
            spec.name.clone(),
            TensorData::from_bytes_vec(bytes, spec.shape.clone(), DType::F32),
        );
    }
    Ok(data)
}

fn read_f32(view: &TensorView<'_>) -> Vec<f32> {
    view.data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

/// Float64 NLL oracle: `log(sum(exp(z-max))) + max - z_target` per target,
/// summed before weighting by token count or raw bytes, not by document count.
fn evaluate(
    model: &Model,
    source: &VerifiedBundle,
    device: &Device,
    held_out: &[Vec<u16>],
    loop_count: Option<u32>,
) -> Result<LossReport, ExportError> {
    let start = Instant::now();
    let mut nll = 0.0;
    let mut tokens = TokenCount::new(0);
    let mut text_bytes = 0_u64;
    let vocab = source.config().shape().vocab_size;
    for row in held_out {
        let count = row.len().checked_sub(1).filter(|&n| n > 0).ok_or_else(|| {
            invalid("held-out evaluation requires at least two tokens per document")
        })?;
        let scores = Prefix::unpadded(&row[..count])?.native(model, device, loop_count)?;
        for (logits, &target) in scores.chunks_exact(vocab).zip(&row[1..]) {
            let target_logit = logits
                .get(usize::from(target))
                .ok_or_else(|| invalid("held-out target out of vocabulary"))?;
            if logits.iter().any(|x| !x.is_finite()) {
                return Err(invalid("nonfinite evaluation logits"));
            }
            let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
            nll += sum.ln() + (max - f64::from(*target_logit));
            let n = source
                .tokenizer()
                .token_bytes(target)
                .map_or(0, |bytes| bytes.len() as u64);
            text_bytes = text_bytes
                .checked_add(n)
                .ok_or_else(|| invalid("held-out byte count overflow"))?;
        }
        tokens = tokens
            .checked_add(TokenCount::new(count as u64))
            .map_err(|error| invalid(error.to_string()))?;
    }
    if tokens.get() == 0 || text_bytes == 0 || !nll.is_finite() {
        return Err(invalid(
            "PTQ evaluation requires held-out text with finite scores",
        ));
    }
    let cross_entropy = nll / tokens.get() as f64;
    let perplexity = cross_entropy.exp();
    Ok(LossReport {
        nll,
        tokens,
        text_bytes,
        cross_entropy,
        perplexity: perplexity.is_finite().then_some(perplexity),
        bits_per_byte: nll / (text_bytes as f64 * std::f64::consts::LN_2),
        elapsed: start.elapsed(),
    })
}
