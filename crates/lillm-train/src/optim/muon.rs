//! Logical matrix ownership and device-side Muon orthogonalisation.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use burn::prelude::Tensor;
use lillm_core::registry::ParamSpec;
use serde::{Deserialize, Serialize};

use super::{
    Group, MatrixOptimizer, Membership, Muon, MuonScaling, MuonSplit, OptimError, OptimizerConfig,
    Orthogonalization,
};

/// One logical matrix backed by contiguous output rows of a Muon parent.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MuonSlice {
    /// Stable operator identity, independent of how matrices are packed.
    pub logical_id: String,
    /// First output row, inclusive.
    pub row_start: usize,
    /// Last output row, exclusive.
    pub row_end: usize,
}

/// Physical FP32 parameter that owns one momentum tensor, counter and decay.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MuonParent {
    /// Stable Burn parameter path, also used to name its state record.
    pub parameter: String,
    /// Physical matrix `[out, in]`.
    pub shape: [usize; 2],
    /// Logical matrices in contiguous output-row order.
    pub slices: Vec<MuonSlice>,
}

impl MuonParent {
    pub(super) fn whole(parameter: &str, shape: [usize; 2]) -> Self {
        Self {
            parameter: parameter.into(),
            shape,
            slices: vec![MuonSlice {
                logical_id: parameter.into(),
                row_start: 0,
                row_end: shape[0],
            }],
        }
    }

    pub(super) fn for_spec(spec: &ParamSpec, split: MuonSplit) -> Result<Self, OptimError> {
        let shape: [usize; 2] = spec
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| OptimError::Membership(spec.name.clone()))?;
        let Some(heads) = spec.attention_heads.filter(|_| split == MuonSplit::Head) else {
            return Ok(Self::whole(&spec.name, shape));
        };
        if heads.count.checked_mul(heads.width) != Some(shape[0]) {
            return Err(OptimError::Membership(spec.name.clone()));
        }
        Ok(Self {
            parameter: spec.name.clone(),
            shape,
            slices: (0..heads.count)
                .map(|head| MuonSlice {
                    logical_id: format!("{}.head.{head}", spec.name),
                    row_start: head * heads.width,
                    row_end: (head + 1) * heads.width,
                })
                .collect(),
        })
    }

    pub(super) fn is_whole_projection(&self) -> bool {
        self.slices.len() == 1 && self.slices[0].logical_id == self.parameter
    }

    /// Partition the momentum-derived direction (not the weights or state) by
    /// output row. Scale by each logical shape before assembling in row order.
    pub(super) fn direction(&self, x: Tensor<1>, cfg: Muon) -> (Tensor<1>, Duration) {
        let x = x.reshape(self.shape);
        let mut elapsed = Duration::ZERO;
        let mut project = |part: Tensor<2>| {
            let [rows, cols] = part.dims();
            let scale = match cfg.scaling {
                MuonScaling::Standard => (rows as f64 / cols as f64).max(1.0).sqrt(),
                MuonScaling::RmsMatched => 0.2 * (rows.max(cols) as f64).sqrt(),
            };
            let start = Instant::now();
            let orthogonal = orthogonalize(part, cfg);
            elapsed += start.elapsed();
            orthogonal.reshape([rows * cols]) * scale
        };
        let direction = if self.slices.len() == 1 {
            // Legacy dense path: no slicing or concatenation.
            project(x)
        } else {
            let parts = self
                .slices
                .iter()
                .map(|slice| {
                    project(
                        x.clone()
                            .slice([slice.row_start..slice.row_end, 0..self.shape[1]]),
                    )
                })
                .collect();
            Tensor::cat(parts, 0)
        };
        (direction, elapsed)
    }
}

pub(super) fn unfused_layout(
    config: OptimizerConfig,
    membership: &[Membership],
) -> Result<Vec<MuonParent>, OptimError> {
    let MatrixOptimizer::Muon(cfg) = config.matrix else {
        return Ok(Vec::new());
    };
    membership
        .iter()
        .filter(|member| member.assignment.group == Group::Matrix)
        .map(|member| {
            if cfg.split == MuonSplit::Head {
                return Err(OptimError::Config(
                    "head-split Muon requires explicit logical layout",
                ));
            }
            let shape = member
                .shape
                .as_slice()
                .try_into()
                .map_err(|_| OptimError::Membership(member.assignment.name.clone()))?;
            Ok(MuonParent::whole(&member.assignment.name, shape))
        })
        .collect()
}

pub(super) fn validate_layout(
    config: OptimizerConfig,
    membership: &[Membership],
    layout: &[MuonParent],
) -> Result<(), OptimError> {
    let mut owners = membership
        .iter()
        .filter(|member| {
            matches!(config.matrix, MatrixOptimizer::Muon(_))
                && member.assignment.group == Group::Matrix
        })
        .peekable();
    if layout.is_empty() && owners.peek().is_none() {
        return Ok(());
    }
    let physical: HashSet<_> = membership
        .iter()
        .flat_map(|m| {
            std::iter::once(m.assignment.name.as_str())
                .chain(m.assignment.aliases.iter().map(String::as_str))
        })
        .collect();
    let mut logical = HashSet::new();
    for parent in layout {
        let invalid =
            || OptimError::Membership(format!("invalid Muon layout for {}", parent.parameter));
        let member = owners.next().ok_or_else(invalid)?;
        if parent.parameter != member.assignment.name
            || parent.shape.as_slice() != member.shape
            || parent.shape.contains(&0)
        {
            return Err(invalid());
        }
        let mut end = 0;
        for slice in &parent.slices {
            let id = slice.logical_id.as_str();
            if id.is_empty()
                || (id != parent.parameter.as_str() && physical.contains(id))
                || !logical.insert(id)
                || slice.row_start != end
                || slice.row_end <= end
                || slice.row_end > parent.shape[0]
            {
                return Err(invalid());
            }
            end = slice.row_end;
        }
        if end != parent.shape[0] {
            return Err(invalid());
        }
    }
    if let Some(missing) = owners.next() {
        return Err(OptimError::Membership(format!(
            "missing Muon layout for {}",
            missing.assignment.name
        )));
    }
    Ok(())
}

// Jordan [R33], December 2024; also recorded in R48 v2 §1.2.
const FIXED_V1: [(f64, f64, f64); 16] = [(3.4445, -4.7750, 2.0315); 16];
const POLAR_SAFETY: f64 = 1.01;

pub(super) fn coefficients(recipe: Orthogonalization) -> &'static [(f64, f64, f64)] {
    match recipe {
        Orthogonalization::QuinticV1 | Orthogonalization::NewtonSchulzFixedV1 => &FIXED_V1,
        Orthogonalization::PolarExpressV1 => &POLAR_EXPRESS_V1,
    }
}

// Amsel et al., https://arxiv.org/html/2505.16932v2#alg1 (R48), degree 5.
// Section 4.3 starts from a guessed lower spectral bound 1e-3 and upper 1.
// Algorithm 1 applies p(x / 1.01) to the first seven polynomials only,
// including for a shorter prefix. The eighth is the stable limiting quintic.
const POLAR_EXPRESS_V1: [(f64, f64, f64); 8] = [
    safe(8.28721201814563, -23.595886519098837, 17.300387312530933),
    safe(4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    safe(3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    safe(3.3184196573706015, -2.488488024314874, 0.51004894012372),
    safe(2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    safe(1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    safe(1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
];

const fn safe(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    let s = POLAR_SAFETY;
    let s2 = s * s;
    (a / s, b / (s2 * s), c / (s2 * s2 * s))
}

/// Approximate polar factor with `X <- aX + (bA+cA²)X`, `A = XXᵀ`.
/// Transpose tall inputs (smaller Gram matrix) and restore orientation.
/// Max-absolute prescaling avoids squaring large original entries. The fixed
/// recipe divides by `max(||X||_F, eps)`; Polar Express adds the source's 1.01
/// divisor so all initial singular values are at most `1/1.01`. Values below
/// the source's guessed lower bound are allowed; zero stays exactly zero.
/// All tensor operations, including the reduction, stay on device in FP32.
pub(super) fn orthogonalize(mut x: Tensor<2>, cfg: Muon) -> Tensor<2> {
    let [rows, cols] = x.dims();
    let transposed = rows > cols;
    if transposed {
        x = x.transpose();
    }
    let scale = x.clone().abs().max().clamp_min(cfg.epsilon);
    x = x / scale.clone().reshape([1, 1]);
    let norm = x.clone().square().sum().sqrt();
    let lower = scale.recip() * cfg.epsilon;
    let norm = norm
        .clone()
        .mask_where(norm.clone().lower(lower.clone()), lower);
    let norm = if cfg.orthogonalization == Orthogonalization::PolarExpressV1 {
        norm * POLAR_SAFETY
    } else {
        norm
    };
    x = x / norm.reshape([1, 1]);
    for &(a, b, c) in &coefficients(cfg.orthogonalization)[..usize::from(cfg.iterations)] {
        let gram = x.clone().matmul(x.clone().transpose());
        let polynomial = gram.clone() * b + gram.clone().matmul(gram) * c;
        x = x.clone() * a + polynomial.matmul(x);
    }
    if transposed { x.transpose() } else { x }
}
