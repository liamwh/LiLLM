//! Bounded executable CPU qualification probes. Each result names what it tested.

use burn::prelude::{Bool, Device, Int, Tensor, TensorData};
use lillm_core::{loss, reference};
use serde::Serialize;

/// Which metered probe to run. No CPU result qualifies a CUDA dtype.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Suite {
    /// Record the CPU backend and software identity.
    Environment,
    /// Masked FP32 CE against an independent f64 implementation.
    Forward,
    /// Burn gradients against independent central differences.
    Backward,
    /// Extreme logits and completely masked target rejection.
    Stability,
    /// Verify and reload a registered pretrain checkpoint, including optimiser state.
    Checkpoint,
}

/// Refuse unknown or duplicate suite names before admitting work.
pub fn parse_suites(names: &[String], has_run: bool) -> Result<Vec<Suite>, QualificationError> {
    if !(1..=5).contains(&names.len()) {
        return Err(QualificationError::Selection);
    }
    let mut suites = Vec::with_capacity(names.len());
    for name in names {
        let suite = match name.as_str() {
            "environment" => Suite::Environment,
            "forward" => Suite::Forward,
            "backward" => Suite::Backward,
            "stability" => Suite::Stability,
            "checkpoint" if has_run => Suite::Checkpoint,
            _ => return Err(QualificationError::Selection),
        };
        if suites.contains(&suite) {
            return Err(QualificationError::Selection);
        }
        suites.push(suite);
    }
    Ok(suites)
}

/// One executed numerical probe against f64.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Probe {
    /// Operation and input case that actually ran.
    pub name: &'static str,
    /// Number of individual checked values.
    pub elements: usize,
    /// Worst absolute result error; expected zeroes use the same absolute floor.
    pub max_absolute_error: f64,
    /// Each value must be within `abs_tol + rel_tol * abs(reference)`.
    pub absolute_tolerance: f64,
    /// Relative term in the same predeclared rule.
    pub relative_tolerance: f64,
}

/// Failed input or a mismatch blocks qualification; no dtype fallback.
#[derive(Debug, thiserror::Error)]
pub enum QualificationError {
    /// Unknown, duplicate or unbound suite request.
    #[error(
        "Select distinct CPU suites (environment, forward, backward, stability, checkpoint); checkpoint requires a run"
    )]
    Selection,
    /// Burn refused the masked-loss fixture.
    #[error(transparent)]
    Loss(#[from] loss::LossError),
    /// The f64 oracle rejected its input.
    #[error(transparent)]
    Reference(#[from] reference::ReferenceError),
    /// Numerical evidence was missing or outside tolerance.
    #[error("qualification failed: {0}")]
    Mismatch(&'static str),
}

const ABS_TOL: f64 = 1e-5;
const REL_TOL: f64 = 1e-4;
const LOGITS: [f32; 9] = [0.2, -0.5, 1.0, -0.4, 0.3, 0.9, 1.2, -0.8, 0.1];
const TARGETS: [i64; 3] = [2, -1, 0];
const MASK: [bool; 3] = [true, false, true];

fn fixture(
    logits: [f32; 9],
    mask: [bool; 3],
    device: &Device,
) -> (Tensor<3>, Tensor<2, Int>, Tensor<2, Bool>) {
    (
        Tensor::from_data(TensorData::new(logits.to_vec(), [1, 3, 3]), device),
        Tensor::from_data(TensorData::new(TARGETS.to_vec(), [1, 3]), device),
        Tensor::from_data(TensorData::new(mask.to_vec(), [1, 3]), device),
    )
}

/// Compare actual masked CE and target count at a plain or large logit scale.
pub fn forward(stress: bool) -> Result<Probe, QualificationError> {
    let logits = if stress {
        [
            10_000.0, 9_997.0, 10_001.0, -16_000.0, 15_000.0, 0.0, -10_000.0, -9998.0, -9999.0,
        ]
    } else {
        LOGITS
    };
    let expected = reference::cross_entropy(&logits.map(f64::from), &TARGETS, &MASK, 3)?;
    let device = Device::flex();
    let (x, y, mask) = fixture(logits, MASK, &device);
    let output = loss::masked_cross_entropy(x, y, mask)?;
    if output.n_valid != expected.n_valid as u64 {
        return Err(QualificationError::Mismatch("masked denominator"));
    }
    let actual = [
        f64::from(output.loss.into_scalar::<f32>()),
        f64::from(output.sum_nll.into_scalar::<f32>()),
    ];
    if stress {
        let (x, y, none) = fixture(logits, [false; 3], &device);
        if !matches!(
            loss::masked_cross_entropy(x, y, none),
            Err(loss::LossError::NoValidTargets)
        ) {
            return Err(QualificationError::Mismatch(
                "all-masked loss must be refused",
            ));
        }
    }
    compare(
        if stress {
            "extreme_masked_ce"
        } else {
            "masked_ce"
        },
        actual,
        [expected.loss, expected.sum_nll],
    )
}

/// Independent central differences of the f64 masked loss over `[1, 3, 3]`.
/// `h=1e-4` perturbs each of the nine logits; masked-row gradients must be zero.
pub fn backward() -> Result<Probe, QualificationError> {
    const H: f64 = 1e-4;
    let device = Device::flex().autodiff();
    let (x, y, mask) = fixture(LOGITS, MASK, &device);
    let x = x.require_grad();
    let output = loss::masked_cross_entropy(x.clone(), y, mask)?;
    let grad = x
        .grad(&output.loss.backward())
        .ok_or(QualificationError::Mismatch("loss detached logits"))?;
    let data = grad
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|_| QualificationError::Mismatch("wrong gradient dtype"))?;
    let actual: [f32; 9] = data
        .try_into()
        .map_err(|_| QualificationError::Mismatch("gradient shape differs"))?;
    let mut expected = [0.0; 9];
    let mut values = LOGITS.map(f64::from);
    for index in 0..values.len() {
        let original = values[index];
        values[index] = original + H;
        let high = reference::cross_entropy(&values, &TARGETS, &MASK, 3)?.loss;
        values[index] = original - H;
        let low = reference::cross_entropy(&values, &TARGETS, &MASK, 3)?.loss;
        values[index] = original;
        expected[index] = (high - low) / (2.0 * H);
    }
    compare(
        "masked_ce_central_difference",
        actual.map(f64::from),
        expected,
    )
}

fn compare<const N: usize>(
    name: &'static str,
    actual: [f64; N],
    expected: [f64; N],
) -> Result<Probe, QualificationError> {
    let mut max_absolute_error = 0.0_f64;
    for (got, want) in actual.into_iter().zip(expected) {
        let error = (got - want).abs();
        if !error.is_finite() || error > ABS_TOL + REL_TOL * want.abs() {
            return Err(QualificationError::Mismatch(name));
        }
        max_absolute_error = max_absolute_error.max(error);
    }
    Ok(Probe {
        name,
        elements: N,
        max_absolute_error,
        absolute_tolerance: ABS_TOL,
        relative_tolerance: REL_TOL,
    })
}
