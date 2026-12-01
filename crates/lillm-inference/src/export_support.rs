use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use lillm_core::config::ModelConfig;
use lillm_core::model::{ForwardInput, Model};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub(crate) const MAX_WEIGHTS: usize = 512 * 1024 * 1024;
pub(crate) const MAX_METADATA: usize = 16 * 1024 * 1024;
const MAX_VALIDATION_ELEMENTS: usize = 8 * 1024 * 1024;

/// An export was rejected or failed before it could be verified.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExportError {
    /// A file could not be read, written or published.
    #[error("{path}: {source}")]
    Io {
        /// The affected file or directory.
        path: std::path::PathBuf,
        /// Filesystem failure.
        #[source]
        source: std::io::Error,
    },
    /// Malformed, inconsistent or out-of-bounds inputs.
    #[error("invalid export: {0}")]
    Invalid(String),
    /// The requested configuration is unsupported.
    #[error(transparent)]
    Unsupported(#[from] crate::capability::Unsupported),
    /// An independent runtime could not load or execute the artefact.
    #[error("export runtime: {0}")]
    Runtime(String),
    /// A numeric or token parity gate failed.
    #[error("export parity: {0}")]
    Parity(String),
    /// Malformed JSON.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Invalid tensor container.
    #[error(transparent)]
    SafeTensors(#[from] safetensors::SafeTensorError),
    /// Invalid architecture.
    #[error(transparent)]
    Config(#[from] lillm_core::config::ConfigError),
    /// Native model construction or execution failed.
    #[error(transparent)]
    Model(#[from] lillm_core::model::ModelError),
    /// Native tokenizer reconstruction or encoding failed.
    #[error(transparent)]
    Tokenizer(#[from] lillm_data::tokenizer::TokenizerError),
    /// Native tokenizer decoding failed.
    #[error(transparent)]
    Decode(#[from] lillm_data::tokenizer::DecodeError),
}

pub(crate) fn io(path: &Path) -> impl FnOnce(std::io::Error) -> ExportError + '_ {
    move |source| ExportError::Io {
        path: path.into(),
        source,
    }
}

pub(crate) fn invalid(reason: impl Into<String>) -> ExportError {
    ExportError::Invalid(reason.into())
}

pub(crate) fn runtime(reason: impl std::fmt::Display) -> ExportError {
    ExportError::Runtime(reason.to_string())
}

pub(crate) fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub(crate) fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>, ExportError> {
    let (file, len) = open_bounded(path, max)?;
    let mut bytes = Vec::with_capacity(len);
    file.take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io(path))?;
    if bytes.len() != len {
        return Err(invalid(format!(
            "{} changed length while reading",
            path.display()
        )));
    }
    Ok(bytes)
}

fn open_bounded(path: &Path, max: usize) -> Result<(File, usize), ExportError> {
    if !path.symlink_metadata().map_err(io(path))?.is_file() {
        return Err(invalid(format!("{} is not a regular file", path.display())));
    }
    let file = File::open(path).map_err(io(path))?;
    let metadata = file.metadata().map_err(io(path))?;
    if !metadata.is_file() || metadata.len() > max as u64 {
        return Err(invalid(format!(
            "{} exceeds the {max}-byte file limit",
            path.display()
        )));
    }
    Ok((file, metadata.len() as usize))
}

pub(crate) fn file_digest(path: &Path, max: usize) -> Result<(String, u64), ExportError> {
    let (file, len) = open_bounded(path, max)?;
    let mut hash = Sha256::new();
    let count = std::io::copy(&mut file.take(max as u64 + 1), &mut hash).map_err(io(path))?;
    if count != len as u64 {
        return Err(invalid(format!(
            "{} changed length while reading",
            path.display()
        )));
    }
    Ok((hex::encode(hash.finalize()), count))
}

pub(crate) fn write_file(path: &Path, bytes: &[u8]) -> Result<(), ExportError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io(path))?;
    file.write_all(bytes).map_err(io(path))?;
    file.sync_all().map_err(io(path))
}

pub(crate) fn write_json(path: &Path, value: &impl Serialize) -> Result<(), ExportError> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io(path))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.write_all(b"\n").map_err(io(path))?;
    writer.flush().map_err(io(path))?;
    writer.get_ref().sync_all().map_err(io(path))
}

pub(crate) fn stage(destination: &Path) -> Result<tempfile::TempDir, ExportError> {
    if destination.file_name().is_none() {
        return Err(invalid("export destination must name a new directory"));
    }
    tempfile::Builder::new()
        .prefix(".lillm-export-")
        .tempdir_in(parent(destination))
        .map_err(io(destination))
}

fn parent(destination: &Path) -> &Path {
    destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(crate) fn commit(stage: tempfile::TempDir, destination: &Path) -> Result<(), ExportError> {
    File::open(stage.path())
        .and_then(|f| f.sync_all())
        .map_err(io(stage.path()))?;
    // Never replace another job's directory, including an empty one.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    rustix::fs::renameat_with(
        rustix::fs::CWD,
        stage.path(),
        rustix::fs::CWD,
        destination,
        rustix::fs::RenameFlags::NOREPLACE,
    )
    .map_err(|error| io(destination)(error.into()))?;
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    return Err(invalid(
        "atomic no-replace export publication requires Linux or macOS",
    ));
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    File::open(parent(destination))
        .and_then(|f| f.sync_all())
        .map_err(io(destination))
}

/// Row-major inputs for full-prefix inference. Mask `true` admits a key;
/// causal order is determined by column, not by rotary position. Padding query
/// logits are defined (all-masked attention contributes zero), but are not tokens
/// to sample. Packed segments are not supported.
#[derive(Clone, Debug)]
pub struct Prefix {
    batch: usize,
    sequence: usize,
    ids: Vec<i64>,
    positions: Vec<i64>,
    valid: Vec<bool>,
}

impl Prefix {
    /// Builds matching nonempty `[batch, sequence]` inputs.
    pub fn new(
        batch: usize,
        sequence: usize,
        ids: Vec<i64>,
        positions: Vec<i64>,
        valid: Vec<bool>,
    ) -> Result<Self, ExportError> {
        if batch == 0
            || sequence == 0
            || batch.checked_mul(sequence) != Some(ids.len())
            || positions.len() != ids.len()
            || valid.len() != ids.len()
        {
            return Err(invalid(
                "prefix arrays must have the same nonempty [batch, sequence] shape",
            ));
        }
        Ok(Self {
            batch,
            sequence,
            ids,
            positions,
            valid,
        })
    }

    /// One unpadded row, with positions starting at zero.
    pub fn unpadded(ids: &[u16]) -> Result<Self, ExportError> {
        Self::new(
            1,
            ids.len(),
            ids.iter().map(|&x| i64::from(x)).collect(),
            (0..ids.len() as i64).collect(),
            vec![true; ids.len()],
        )
    }

    pub(crate) fn dims(&self) -> [usize; 2] {
        [self.batch, self.sequence]
    }
    pub(crate) fn ids(&self) -> &[i64] {
        &self.ids
    }
    pub(crate) fn positions(&self) -> &[i64] {
        &self.positions
    }
    pub(crate) fn valid(&self) -> &[bool] {
        &self.valid
    }

    pub(crate) fn check(&self, cfg: &ModelConfig) -> Result<(), ExportError> {
        let s = cfg.shape();
        if self.sequence > s.context_length
            || self
                .ids
                .iter()
                .any(|&id| !(0..s.vocab_size as i64).contains(&id))
            || self
                .positions
                .iter()
                .any(|&id| !(0..s.context_length as i64).contains(&id))
        {
            return Err(invalid(
                "prefix contains a token, position or sequence outside the model bounds",
            ));
        }
        let per_token = s
            .n_q_heads
            .checked_mul(self.sequence)
            .map(|a| a.max(s.vocab_size));
        if per_token
            .and_then(|n| n.checked_mul(self.ids.len()))
            .is_none_or(|n| n > MAX_VALIDATION_ELEMENTS)
        {
            return Err(invalid("prefix exceeds the validation activation limit"));
        }
        Ok(())
    }

    pub(crate) fn native(
        &self,
        model: &Model,
        device: &Device,
        loop_count: Option<u32>,
    ) -> Result<Vec<f32>, ExportError> {
        self.check(model.config())?;
        let [b, t] = self.dims();
        let keys = self.valid.chunks_exact(t);
        let mask: Vec<bool> = keys
            .flat_map(|row| row.iter().copied().cycle().take(t * t))
            .collect();
        let ids = |array: &[i64]| {
            Tensor::from_data(
                TensorData::new(array.iter().map(|&x| x as i32).collect::<Vec<_>>(), [b, t]),
                device,
            )
        };
        let logits = model
            .forward(ForwardInput {
                token_ids: ids(&self.ids),
                position_ids: ids(&self.positions),
                attention_mask: Tensor::from_data(TensorData::new(mask, [b, 1, t, t]), device),
                loop_count,
            })?
            .logits;
        logits
            .into_data()
            .try_into_vec::<f32>()
            .map_err(|error| invalid(format!("native FP32 logits: {error}")))
    }
}

/// Summary of an absolute-plus-relative parity gate. Agreement is required
/// for unambiguous rows even when every individual score is within tolerance.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogitParity {
    /// Number of individual scores compared.
    pub scores: usize,
    /// Largest absolute score difference.
    pub max_absolute_error: f64,
    /// Root-mean-square score difference.
    pub rms_error: f64,
    /// Number of compared rows within two error allowances of a top-score tie.
    pub ambiguous_rows: usize,
    /// Number of compared rows with the same greedy decision.
    pub greedy_matches: usize,
    /// Number of compared rows.
    pub rows: usize,
}

pub(crate) const FP32_TOLERANCE: (f64, f64) = (1e-5, 1e-4);

pub(crate) struct ParityCheck {
    abs: f64,
    rel: f64,
    squares: f64,
    report: LogitParity,
}

impl ParityCheck {
    pub(crate) fn new((abs, rel): (f64, f64)) -> Self {
        Self {
            abs,
            rel,
            squares: 0.0,
            report: LogitParity::default(),
        }
    }
    pub(crate) fn compare(
        &mut self,
        expected: &[f32],
        actual: &[f32],
        vocab: usize,
    ) -> Result<(), ExportError> {
        if expected.len() != actual.len()
            || expected.is_empty()
            || !expected.len().is_multiple_of(vocab)
        {
            return Err(ExportError::Parity("logit shape mismatch".into()));
        }
        for (index, (&reference, &observed)) in expected.iter().zip(actual).enumerate() {
            let reference = f64::from(reference);
            let error = (reference - f64::from(observed)).abs();
            if !error.is_finite() || error > self.abs + self.rel * reference.abs() {
                return Err(ExportError::Parity(format!(
                    "score {index}: expected {reference}, observed {observed}; diff {error}"
                )));
            }
            self.report.max_absolute_error = self.report.max_absolute_error.max(error);
            self.squares += error * error;
        }
        self.report.scores += expected.len();
        for (reference, observed) in expected.chunks_exact(vocab).zip(actual.chunks_exact(vocab)) {
            let best = argmax(reference);
            let second = reference
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != best)
                .map(|(_, &x)| x)
                .fold(f32::NEG_INFINITY, f32::max);
            let top = f64::from(reference[best]);
            let runner_up = f64::from(second);
            let ambiguous =
                top - runner_up <= 2.0 * self.abs + self.rel * (top.abs() + runner_up.abs());
            let matched = best == argmax(observed);
            if !matched && !ambiguous {
                return Err(ExportError::Parity(
                    "greedy decision differs outside tie tolerance".into(),
                ));
            }
            self.report.ambiguous_rows += usize::from(ambiguous);
            self.report.greedy_matches += usize::from(matched);
            self.report.rows += 1;
        }
        Ok(())
    }
    pub(crate) fn finish(mut self) -> LogitParity {
        self.report.rms_error = (self.squares / self.report.scores as f64).sqrt();
        self.report
    }
}

pub(crate) fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(best, value), (i, &x)| {
            if x > value { (i, x) } else { (best, value) }
        })
        .0
}
