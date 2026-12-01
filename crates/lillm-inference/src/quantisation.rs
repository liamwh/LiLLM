//! Symmetric per-tensor INT8 and packed INT4 post-training quantisation.
//!
//! This path reduces storage. Inference restores FP32 weights before Burn
//! executes the normal graph; no quantised kernel or speed-up is assumed.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The stored symmetric code set. The most-negative signed code is unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// Signed octets in `[-127, 127]`.
    Int8,
    /// Two signed nibbles per octet in `[-7, 7]`, first code in the low bits.
    Int4,
}

impl Precision {
    fn qmax(self) -> i8 {
        match self {
            Self::Int8 => 127,
            Self::Int4 => 7,
        }
    }

    /// Bytes for `elements` codes, not including the scale or shape metadata.
    pub fn packed_len(self, elements: usize) -> usize {
        match self {
            Self::Int8 => elements,
            Self::Int4 => elements.div_ceil(2),
        }
    }
}

/// A validated shape/scale/code payload for one weight matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedWeights {
    precision: Precision,
    shape: [usize; 2],
    scale: f64,
    codes: Vec<u8>,
}

/// Checked quantisation and decoding error.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum QuantisationError {
    /// Expected positive dimensions matching the number of source elements.
    #[error("invalid weight matrix dimensions")]
    Shape,
    /// Every element must be finite before calibration.
    #[error("weight {0} is not finite")]
    Nonfinite(usize),
    /// An encoded payload did not match its format or dimension metadata.
    #[error("invalid packed quantisation scale, length or signed code")]
    Encoding,
}

impl PackedWeights {
    /// For row-major matrix `W:[out,in]`, set `s = max(abs(W))/qmax`
    /// and `q_i = clamp(round(W_i/s), -qmax, qmax)`. The zero matrix uses
    /// `s=1`; use f64 for the scale to preserve subnormal FP32 values.
    pub fn pack(
        shape: [usize; 2],
        weights: &[f32],
        precision: Precision,
    ) -> Result<Self, QuantisationError> {
        let count = elements(shape)?;
        if count != weights.len() {
            return Err(QuantisationError::Shape);
        }
        let max_abs = weights
            .iter()
            .copied()
            .enumerate()
            .try_fold(0_f64, |max, (i, weight)| {
                if weight.is_finite() {
                    Ok(max.max(f64::from(weight).abs()))
                } else {
                    Err(QuantisationError::Nonfinite(i))
                }
            })?;
        let qmax = f64::from(precision.qmax());
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / qmax };
        let quantise = |w: f32| (f64::from(w) / scale).round().clamp(-qmax, qmax) as i8 as u8;
        let codes = match precision {
            Precision::Int8 => weights.iter().copied().map(quantise).collect(),
            Precision::Int4 => weights
                .chunks(2)
                .map(|w| {
                    let low = quantise(w[0]) & 0x0f;
                    low | (w.get(1).map_or(0, |&w| quantise(w) & 0x0f) << 4)
                })
                .collect(),
        };
        Ok(Self {
            precision,
            shape,
            scale,
            codes,
        })
    }

    /// Validate persisted payload. The extra nibble in an odd-length INT4
    /// matrix must be zero; noncanonical representations fail instead of
    /// producing a silently altered model.
    pub fn from_codes(
        shape: [usize; 2],
        precision: Precision,
        scale: f64,
        codes: Vec<u8>,
    ) -> Result<Self, QuantisationError> {
        let count = elements(shape)?;
        if !scale.is_finite() || scale <= 0.0 || codes.len() != precision.packed_len(count) {
            return Err(QuantisationError::Encoding);
        }
        let valid = match precision {
            Precision::Int8 => !codes.contains(&0x80),
            Precision::Int4 => {
                !codes.iter().any(|&b| b & 0x0f == 0x08 || b >> 4 == 0x08)
                    && (count.is_multiple_of(2) || codes.last().is_some_and(|&b| b >> 4 == 0))
            }
        };
        if !valid {
            return Err(QuantisationError::Encoding);
        }
        let packed = Self {
            precision,
            shape,
            scale,
            codes,
        };
        // FP32 rounding when abs(W) was f32::MAX is valid; reject overflow,
        // checking only the maximum used code to bound all other entries.
        let max_code = packed.iter_codes().map(i8::unsigned_abs).max().unwrap_or(0);
        if !(f64::from(max_code) * scale).is_finite()
            || !((f64::from(max_code) * scale) as f32).is_finite()
        {
            return Err(QuantisationError::Encoding);
        }
        Ok(packed)
    }

    /// Original matrix dimensions `[out,in]`.
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Common positive multiplier for the integer codes.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Packed bytes, in row-major order.
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    fn iter_codes(&self) -> impl Iterator<Item = i8> + '_ {
        (0..self.shape[0] * self.shape[1]).map(|index| match self.precision {
            Precision::Int8 => self.codes[index] as i8,
            Precision::Int4 => {
                let nibble = (self.codes[index / 2] >> ((index % 2) * 4)) & 0x0f;
                ((nibble << 4) as i8) >> 4
            }
        })
    }

    /// `W'_i = q_i*s`, with one final FP32 rounding. In exact arithmetic,
    /// `|W'_i-W_i| <= s/2` for values within the calibrated range.
    pub fn unpack(&self) -> Vec<f32> {
        self.iter_codes()
            .map(|q| (f64::from(q) * self.scale) as f32)
            .collect()
    }
}

fn elements([rows, columns]: [usize; 2]) -> Result<usize, QuantisationError> {
    rows.checked_mul(columns)
        .filter(|&n| n > 0)
        .ok_or(QuantisationError::Shape)
}

mod artefact;
#[cfg(test)]
mod tests;
pub use artefact::{Manifest, QuantisedModel, publish};
