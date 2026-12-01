#![allow(clippy::unwrap_used)]

use approx::assert_relative_eq;
use burn::tensor::TensorData;

use crate::reference;

use super::*;

fn tensor<const D: usize>(v: &[f64], shape: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::from_data(
        TensorData::new(v.iter().map(|&x| x as f32).collect(), shape),
        dev,
    )
}

fn values<const D: usize>(x: Tensor<D>) -> Vec<f64> {
    x.into_data()
        .try_to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

#[test]
fn gated_norm_f64_oracle_central_differences_cover_input_gain_and_both_projections() {
    let dev = Device::flex().autodiff();
    let eps = 0.02;
    let inputs: [&[f64]; 4] = [
        &[0.4, -0.3, 0.9, -1.8, 1.4, 0.7],
        &[0.7, 1.2, 1.8],
        &[0.23, -0.4, 0.54, -0.3, 0.1, 0.44],
        &[-0.4, 0.53, 0.4, -0.22, -0.87, 0.15],
    ];
    let [x, gamma, down, up] = inputs;
    let x_tensor = tensor(x, [1, 2, 3], &dev).require_grad();
    let gamma = Param::from_tensor(tensor(gamma, [3], &dev));
    let gate = BottleneckGate {
        down: Param::from_tensor(tensor(down, [2, 3], &dev)),
        up: Param::from_tensor(tensor(up, [3, 2], &dev)),
    };
    let seed = [0.55, -0.66, 0.21, 0.26, 0.53, -0.49];
    let oracle = |args: [&[f64]; 4]| {
        reference::gated_norm(args[0], args[1], eps, args[2], args[3], 2).unwrap()
    };
    let out = pre_norm(x_tensor.clone(), &gamma, eps, Some(&gate), false).0;
    for (got, want) in values(out.clone()).into_iter().zip(oracle(inputs)) {
        assert_relative_eq!(got, want, epsilon = 1e-6, max_relative = 1e-5);
    }
    let grads = (out * tensor(&seed, [1, 2, 3], &dev)).sum().backward();
    let actual = [
        values(x_tensor.grad(&grads).unwrap()),
        values(gamma.val().grad(&grads).unwrap()),
        values(gate.down.val().grad(&grads).unwrap()),
        values(gate.up.val().grad(&grads).unwrap()),
    ];
    for (operand, actual) in actual.into_iter().enumerate() {
        assert!(actual.iter().any(|g| g.abs() > 1e-4));
        let mut shifted = inputs[operand].to_vec();
        let objective = |shifted: &[f64]| {
            let mut args = inputs;
            args[operand] = shifted;
            oracle(args)
                .iter()
                .zip(seed)
                .map(|(y, c)| y * c)
                .sum::<f64>()
        };
        let h = 1e-5;
        for (i, got) in actual.into_iter().enumerate() {
            let point = shifted[i];
            shifted[i] = point + h;
            let plus = objective(&shifted);
            shifted[i] = point - h;
            let minus = objective(&shifted);
            shifted[i] = point;
            assert_relative_eq!(
                got,
                (plus - minus) / (2.0 * h),
                epsilon = 2e-6,
                max_relative = 1e-4
            );
        }
    }
}

#[test]
fn gated_norm_extreme_values_saturate_without_overflow_and_zero_stays_zero() {
    let dev = Device::flex();
    let input = [1e30, -1e30, -1e30, 1e30, 0.0, 0.0];
    let gain = [0.75, 1.5];
    let down = [1000.0, 0.0];
    let up = [1000.0, -1000.0];
    let eps = 1e-5;
    let gamma = Param::from_tensor(tensor(&gain, [2], &dev));
    let gate = BottleneckGate {
        down: Param::from_tensor(tensor(&down, [1, 2], &dev)),
        up: Param::from_tensor(tensor(&up, [2, 1], &dev)),
    };
    let run = || {
        pre_norm(
            tensor(&input, [1, 3, 2], &dev),
            &gamma,
            eps,
            Some(&gate),
            true,
        )
    };
    let (out, sample) = run();
    for (got, want) in values(out)
        .into_iter()
        .zip(reference::gated_norm(&input, &gain, eps, &down, &up, 1).unwrap())
    {
        assert_relative_eq!(got, want, epsilon = 1e-6);
    }
    let layer = LogicalLayer {
        physical_block: 0,
        iteration: 0,
    };
    let reports = summarize(vec![(layer, sample.unwrap(), run().1.unwrap())]).unwrap();
    let summary = &reports[0].attention;
    assert_eq!(summary.samples, 6);
    assert_eq!((summary.p05, summary.p50, summary.p95), (0.0, 0.5, 1.0));
    assert_eq!(summary.saturation_fraction, 2.0 / 6.0);
    assert_relative_eq!(
        summary.activation_rms,
        (1.265625_f64 / 6.0).sqrt(),
        epsilon = 1e-6
    );
}
