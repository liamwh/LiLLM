#![allow(clippy::unwrap_used)]

use approx::assert_relative_eq;
use burn::prelude::Int;

use super::*;

#[test]
fn bpb_excludes_control_and_unscored_input_bytes() {
    let device = Device::flex();
    let rows: [[f64; 3]; 4] = [
        [1.0, -1.0, 0.1],
        [0.3, 0.2, 0.1],
        [1.0e3, -1.0e3, 0.0],
        [1.5, 0.0, 2.0],
    ];
    let vals: Vec<f32> = rows.into_iter().flatten().map(|n| n as f32).collect();
    let ints = Tensor::<2, Int>::from_data(TensorData::new(vec![2i32, 0, -1, 2], [1, 4]), &device);
    let bools = |m| Tensor::<2, Bool>::from_data(TensorData::new(m, [1, 4]), &device);
    let scored = score(
        Tensor::from_data(TensorData::new(vals, [1, 4, 3]), &device),
        ints,
        bools(vec![true, true, false, true]),
        Some(bools(vec![true, false, false, true])),
    )
    .unwrap();
    let oracle = |i: usize, k: usize| {
        rows[i]
            .iter()
            .map(|x| (x - rows[i][k]).exp())
            .sum::<f64>()
            .ln()
    };
    let tokens = oracle(0, 2) + oracle(1, 0) + oracle(3, 2);
    let text = oracle(0, 2) + oracle(3, 2);
    let report = Totals {
        sum_nll: scored.sum,
        valid: TokenCount::new(3),
        processed: TokenCount::new(4),
        correct: TokenCount::new(scored.correct),
        text_sum_nll: scored.text,
        annotated: Some(true),
        bytes: 6,
        batches: 1,
    }
    .report(true, None, None)
    .unwrap();
    assert_relative_eq!(report.sum_nll, tokens, epsilon = 1e-6);
    assert_relative_eq!(report.cross_entropy, tokens / 3.0, epsilon = 1e-6);
    assert_relative_eq!(
        report.perplexity.unwrap(),
        (tokens / 3.0).exp(),
        epsilon = 1e-6
    );
    assert_relative_eq!(
        report.bits_per_byte.unwrap(),
        text / (6.0 * 2.0f64.ln()),
        epsilon = 1e-6
    );
    assert_eq!(
        report.correct_tokens.get(),
        2,
        "unscored padding cannot inflate accuracy"
    );
}

#[test]
fn does_not_report_infinite_perplexity_or_unmeasured_bpb() {
    let scores = Totals {
        sum_nll: 1000.0,
        valid: TokenCount::new(1),
        processed: TokenCount::new(1),
        ..Totals::default()
    }
    .report(false, None, None)
    .unwrap();
    assert_eq!(
        scores.perplexity, None,
        "overflowing perplexity must be unavailable"
    );
    assert_eq!(
        scores.bits_per_byte, None,
        "BPB requires exact natural token byte coverage"
    );
}
