#![allow(clippy::unwrap_used)]

use approx::assert_relative_eq;
use proptest::prelude::*;

use super::*;

mod semantic;

fn tensor(values: &[f64]) -> Tensor<1> {
    Tensor::from_data(
        TensorData::new(values.iter().map(|&v| v as f32).collect(), [values.len()]),
        &Device::flex(),
    )
}

fn read(values: Tensor<1>) -> Vec<f64> {
    values
        .into_data()
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .map(|&v| f64::from(v))
        .collect()
}

fn close(received: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(received.len(), expected.len(), "state vector size differs");
    for (&received, &expected) in received.iter().zip(expected) {
        assert_relative_eq!(
            received,
            expected,
            epsilon = tolerance,
            max_relative = tolerance
        );
    }
}

#[test]
fn adamw_vector_keeps_bias_correction_and_decay_separate() {
    let cfg = AdamW {
        rate: Rate {
            peak_lr: 0.13,
            peak_decay: 0.08,
        },
        beta1: 0.7,
        beta2: 0.8,
        epsilon: 0.15,
    };
    let mut w = [0.5f64, -2.0, 3.5, 0.0];
    let mut m = [0.0; 4];
    let mut v = [0.0; 4];
    let mut weights = tensor(&w);
    let mut slot = None;
    for (i, g) in [
        [-0.8, 0.2, 0.0, 0.001],
        [1.0, 0.0, -0.5, -0.8],
        [-0.2, -3.0, 1.0, 0.6],
    ]
    .into_iter()
    .enumerate()
    {
        let t = (i + 1) as i32;
        let multiplier = [1.0, 0.0, 0.5][i];
        let lr = multiplier * cfg.rate.peak_lr;
        let delta = multiplier * cfg.rate.peak_decay;
        (weights, slot) = update_parameter(
            MatrixOptimizer::AdamW(cfg),
            weights,
            tensor(&g),
            slot.as_ref(),
            None,
            (lr, delta),
        )
        .map(|(weight, slot, _)| (weight, Some(slot)))
        .unwrap();
        for j in 0..4 {
            m[j] += (g[j] - m[j]) * (1.0 - cfg.beta1);
            v[j] += (g[j] * g[j] - v[j]) * (1.0 - cfg.beta2);
            let denom = (v[j] / (1.0 - cfg.beta2.powi(t))).sqrt() + cfg.epsilon;
            w[j] -= delta * w[j] + lr * m[j] / ((1.0 - cfg.beta1.powi(t)) * denom);
        }
        let got = slot.as_ref().unwrap();
        assert_eq!(
            got.step.get(),
            t as u64,
            "zero LR still observes the gradient and advances the state"
        );
        close(&read(got.first.clone()), &m, 1e-6);
        close(&read(got.second.clone().unwrap()), &v, 1e-6);
        close(&read(weights.clone()), &w, 1e-6);
    }
}

// Reference expands the polynomial independently as X, (XX^T)X and
// (XX^T)((XX^T)X). It never transposes, even for tall matrices.
fn polar(mut x: Vec<f64>, rows: usize, cols: usize, eps: f64, iterations: u8) -> Vec<f64> {
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(eps);
    x.iter_mut().for_each(|v| *v /= norm);
    for _ in 0..iterations {
        let mut gram = vec![0.0; rows * rows];
        for i in 0..rows {
            for k in 0..rows {
                gram[i * rows + k] = (0..cols).map(|j| x[i * cols + j] * x[k * cols + j]).sum();
            }
        }
        let apply = |input: &[f64]| -> Vec<f64> {
            (0..rows * cols)
                .map(|ij| {
                    (0..rows)
                        .map(|k| gram[(ij / cols) * rows + k] * input[k * cols + ij % cols])
                        .sum()
                })
                .collect()
        };
        let first = apply(&x);
        let second = apply(&first);
        for i in 0..x.len() {
            x[i] = 3.4445 * x[i] - 4.7750 * first[i] + 2.0315 * second[i];
        }
    }
    x
}

fn muon_parity(rows: usize, cols: usize, initial: Vec<f64>, scaling: MuonScaling, nesterov: bool) {
    let cfg = Muon {
        scaling,
        nesterov,
        momentum: 0.6,
        ..Muon::default()
    };
    let parent = MuonParent::whole("weight", [rows, cols]);
    let mut weight = vec![0.27; rows * cols];
    let mut momentum = vec![0.0; rows * cols];
    let mut actual = tensor(&weight);
    let mut slot = None;
    for k in [1.0, -0.1, 0.0] {
        let grad: Vec<_> = initial.iter().map(|v| k * v).collect();
        let lr = 0.008;
        let decay = 0.022;
        (actual, slot) = update_parameter(
            MatrixOptimizer::Muon(cfg),
            actual,
            tensor(&grad),
            slot.as_ref(),
            Some(&parent),
            (lr, decay),
        )
        .map(|(weight, slot, _)| (weight, Some(slot)))
        .unwrap();
        let mut direction = Vec::new();
        for (m, g) in momentum.iter_mut().zip(grad) {
            *m = g + cfg.momentum * *m;
            direction.push(if nesterov { g + cfg.momentum * *m } else { *m });
        }
        let scale = match scaling {
            MuonScaling::Standard => {
                if rows > cols {
                    (rows as f64 / cols as f64).sqrt()
                } else {
                    1.0
                }
            }
            MuonScaling::RmsMatched => (0.04 * rows.max(cols) as f64).sqrt(),
        };
        for (w, dir) in
            weight
                .iter_mut()
                .zip(polar(direction, rows, cols, cfg.epsilon, cfg.iterations))
        {
            *w = (1.0 - decay) * *w - lr * scale * dir;
        }
        let actual_slot = slot.as_ref().unwrap();
        assert!(
            actual_slot.second.is_none(),
            "Muon wrongly allocated a second moment"
        );
        close(&read(actual_slot.first.clone()), &momentum, 1e-6);
        close(&read(actual.clone()), &weight, 2e-5);
    }
}

#[test]
fn muon_zero_near_zero_and_rank_deficient() {
    muon_parity(3, 2, vec![0.0; 6], MuonScaling::Standard, true);
    muon_parity(
        2,
        3,
        vec![1e-16, 2e-16, 3e-16, -1e-16, -2e-16, -3e-16],
        MuonScaling::RmsMatched,
        false,
    );
    muon_parity(
        2,
        2,
        vec![1.0, 2.0, 3.0, 6.0],
        MuonScaling::RmsMatched,
        true,
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 8, rng_seed: proptest::test_runner::RngSeed::Fixed(42), ..ProptestConfig::default() })]
    #[test]
    fn muon_matches_f64_in_both_orientations(
        rows in 2usize..6, cols in 2usize..6, raw in prop::collection::vec(-1.0f64..1.0, 25),
    ) {
        let values = raw[..rows * cols].to_vec();
        muon_parity(rows, cols, values.clone(), MuonScaling::Standard, true);
        muon_parity(rows, cols, values, MuonScaling::RmsMatched, false);
    }
}

#[derive(Module, Debug)]
struct ScalarModel {
    p: Param<Tensor<1>>,
    q: Param<Tensor<1>>,
}

#[test]
fn clipping_rejects_nonfinite_gradients_without_mutating_slots() {
    let device = Device::flex().autodiff();
    let model = ScalarModel {
        p: Param::from_tensor(Tensor::ones([1], &device)),
        q: Param::from_tensor(Tensor::ones([1], &device)),
    }
    .train();
    let config = OptimizerConfig::default();
    let mut optimizer = GroupedOptimizer::new(
        &model,
        config,
        ["p", "q"].map(|name| Assignment {
            name: name.into(),
            aliases: vec![],
            group: Group::Scale,
        }),
    )
    .unwrap();
    let mut grads = GradientsParams::new();
    grads.register(model.p.id, tensor(&[f64::NAN]));
    grads.register(model.q.id, tensor(&[3.0]));
    assert!(
        matches!(
            optimizer.step(&model, grads, 1, 1.0, 1.0),
            Err(OptimError::Nonfinite(_))
        ),
        "NaN gradient must fail the entire update"
    );
    assert_eq!(
        optimizer.state_len(),
        0,
        "an invalid update cannot allocate any committed state"
    );
    let mut grads = GradientsParams::new();
    grads.register(model.p.id, tensor(&[6.0]));
    grads.register(model.q.id, tensor(&[8.0]));
    let (_, stats) = optimizer.step(&model, grads, 2, 1.0, 1.0).unwrap();
    assert_relative_eq!(stats.gradients.norm_before_clip, 5.0, epsilon = 1e-7);
    assert_relative_eq!(stats.gradients.clip_factor, 0.2, epsilon = 1e-7);
    assert_eq!(
        optimizer.state_len(),
        2,
        "one slot per unique updated parameter"
    );
}
