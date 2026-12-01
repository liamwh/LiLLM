//! Next-token loss and sequence log probability contracts.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use approx::assert_relative_eq;
use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::TensorData;
use lillm_core::{
    loss::{LossError, masked_cross_entropy, sequence_log_probs},
    reference,
};

#[test]
fn uniform_and_extreme_logits_with_ignored_rows() {
    let dev = Device::flex();
    let uniform = Tensor::<3>::zeros([1, 2, 512], &dev);
    let ids = Tensor::<2, Int>::from_data([[1, -100]], &dev);
    let mask = Tensor::<2, Bool>::from_data([[true, false]], &dev);
    let out = masked_cross_entropy(uniform, ids, mask).unwrap();
    assert_eq!(out.n_valid, 1);
    assert_relative_eq!(
        out.loss.into_scalar::<f64>(),
        512.0f64.ln(),
        epsilon = 1e-5,
        max_relative = 1e-4
    );
    let rows = [
        10000.0f32,
        9999.0,
        -10000.0,
        f32::NAN,
        f32::INFINITY,
        50.0,
        10.0,
        -5000.0,
        10.0,
        10000.0,
        500.0,
        -500.0,
    ];
    let target = [1, -100, 2, 0];
    let selected = [true, false, true, true];
    let inputs = || {
        (
            Tensor::<3>::from_data(TensorData::new(rows.to_vec(), [2, 2, 3]), &dev),
            Tensor::<2, Int>::from_data(TensorData::new(target.to_vec(), [2, 2]), &dev),
            Tensor::<2, Bool>::from_data(TensorData::new(selected.to_vec(), [2, 2]), &dev),
        )
    };
    let expected =
        reference::cross_entropy(&rows.map(f64::from), &target.map(i64::from), &selected, 3)
            .unwrap();
    let (x, t, m) = inputs();
    let out = masked_cross_entropy(x, t, m).unwrap();
    assert_eq!(out.n_valid, expected.n_valid as u64);
    assert_relative_eq!(
        out.loss.into_scalar::<f64>(),
        expected.loss,
        epsilon = 1e-5,
        max_relative = 1e-4
    );
    assert_relative_eq!(
        out.sum_nll.into_scalar::<f64>(),
        expected.sum_nll,
        epsilon = 1e-5,
        max_relative = 1e-4
    );
    let (x, t, m) = inputs();
    let (logps, counts) = sequence_log_probs(x, t, m).unwrap();
    let logps = logps.into_data().try_to_vec::<f32>().unwrap();
    assert_relative_eq!(
        f64::from(logps[0]),
        -reference::cross_entropy(
            &rows[..6].iter().copied().map(f64::from).collect::<Vec<_>>(),
            &[1, -100],
            &[true, false],
            3,
        )
        .unwrap()
        .sum_nll,
        epsilon = 1e-5,
        max_relative = 1e-4,
    );
    assert_relative_eq!(
        logps.iter().copied().map(f64::from).sum::<f64>(),
        -expected.sum_nll,
        epsilon = 1e-5,
        max_relative = 1e-4
    );
    assert_eq!(counts.into_data().try_to_vec::<f32>().unwrap(), [1.0, 2.0]);
}

#[test]
fn empty_and_invalid_targets() {
    let dev = Device::flex();
    let logits = Tensor::<3>::zeros([1, 1, 3], &dev);
    let ids = Tensor::<2, Int>::from_data([[-100]], &dev);
    let empty = Tensor::<2, Bool>::from_data([[false]], &dev);
    assert_eq!(
        masked_cross_entropy(logits.clone(), ids.clone(), empty.clone()).unwrap_err(),
        LossError::NoValidTargets
    );
    let (sum, count) = sequence_log_probs(logits.clone(), ids.clone(), empty).unwrap();
    assert_eq!(
        (sum.into_scalar::<f32>(), count.into_scalar::<f32>()),
        (0.0, 0.0)
    );
    assert_eq!(
        masked_cross_entropy(logits, ids, Tensor::<2, Bool>::from_data([[true]], &dev))
            .unwrap_err(),
        LossError::TargetOutOfRange
    );
}
