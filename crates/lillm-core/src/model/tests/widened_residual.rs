use serde_json::json;

use super::*;

/// Independent scalar oracle for token-local branch reads and pre-state writes.
pub(super) fn oracle_read(
    state: &[f64],
    gain: &[f64],
    down: &[f64],
    up: &[f64],
    write: &[f64],
    [k, d, r]: [usize; 3],
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let width = k * d;
    let mut norm = Vec::new();
    for token in state.chunks_exact(width) {
        for (row, gain) in token.chunks_exact(d).zip(gain.chunks_exact(d)) {
            let denom = (row.iter().map(|x| x * x).sum::<f64>() / d as f64 + eps).sqrt();
            norm.extend(row.iter().zip(gain).map(|(x, gamma)| gamma * x / denom));
        }
    }
    let a: Vec<_> = norm.iter().map(|n| n / k as f64).collect();
    let sigmoid = |x: f64| (1.0 + (-x).exp()).recip();
    let mut h = reference::linear(&a, down, width, r).unwrap();
    h.iter_mut().for_each(|x| *x *= sigmoid(*x));
    let gates: Vec<_> = reference::linear(&h, up, r, width)
        .unwrap()
        .into_iter()
        .map(sigmoid)
        .collect();
    let read: Vec<_> = gates.iter().zip(norm).map(|(g, n)| g * n).collect();
    let mut input = Vec::new();
    for token in read.chunks_exact(width) {
        for j in 0..d {
            input.push((0..k).map(|i| token[i * d + j]).sum::<f64>() / k as f64);
        }
    }
    let scales = reference::linear(&a, write, width, k)
        .unwrap()
        .into_iter()
        .map(|w| 2.0 * sigmoid(w))
        .collect();
    (input, scales, gates, read)
}

#[test]
fn widened_read_write_oracle_gradients_and_sampled_branch_diagnostics() {
    let dev = Device::flex().autodiff();
    let eps = 0.02;
    let (b, t, d, r) = (2, 2, 3, 2);
    for k in [2, 4] {
        let width = k * d;
        let source: Vec<_> = (0..b * t * width)
            .map(|i| 1.7 * (0.33 + i as f64 * 2.17).sin())
            .collect();
        let gains: Vec<_> = (0..width).map(|i| 0.6 + i as f64 * 0.075).collect();
        let x = floats(&dev, &source, [b, t, width]).require_grad();
        let gain = Param::from_tensor(floats(&dev, &gains, [width]));
        let gate = gated_residual::ResidualGate::new(
            width,
            k,
            r,
            &mut ChaCha20Rng::seed_from_u64(121),
            &dev,
        );
        #[derive(Default)]
        struct Matrices(Vec<(ParamId, Vec<f64>)>);
        impl ModuleVisitor for Matrices {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0.push((param.id, read_floats(param.val())));
            }
        }
        let mut matrices = Matrices::default();
        gate.visit(&mut matrices);
        let [down, up, write]: &[_; 3] = matrices.0.as_slice().try_into().unwrap();
        let args: [&[f64]; 5] = [&source, &gains, &down.1, &up.1, &write.1];
        let oracle = |[state, gain, down, up, write]: [&[f64]; 5]| {
            oracle_read(state, gain, down, up, write, [k, d, r], eps)
        };
        // A non-identity sublayer tests the gradient through the read as well as the write.
        let sublayer = |x: f64| x + 0.3 * x * x;
        let probe: Vec<_> = (0..source.len())
            .map(|i| (0.27 + i as f64 * 1.4).cos())
            .collect();
        let delta = |scales: &[f64], input: &[f64]| {
            (0..source.len())
                .map(|i| scales[i / d] * sublayer(input[(i / width) * d + i % d]))
                .collect::<Vec<_>>()
        };
        let objective = |args: [&[f64]; 5]| {
            let (input, scale, _, _) = oracle(args);
            0.23 * input.iter().map(|x| x * x).sum::<f64>()
                + delta(&scale, &input)
                    .iter()
                    .zip(args[0])
                    .zip(&probe)
                    .map(|((dx, x), p)| (x + dx) * p)
                    .sum::<f64>()
        };
        let run = || {
            let (input, update) = gate.read(&x, &gain, eps, true);
            let y = input.clone() + input.clone().square().mul_scalar(0.3);
            let (after, sample) = update.apply(x.clone(), y);
            (input, after, sample.unwrap())
        };
        let (input, after, sample) = run();
        let (expected, scales, gates, gated) = oracle(args);
        let updates = delta(&scales, &expected);
        parity(&read_floats(input.clone()), &expected);
        let expected_after: Vec<_> = source.iter().zip(&updates).map(|(x, y)| x + y).collect();
        parity(&read_floats(after.clone()), &expected_after);
        let layer = LogicalLayer {
            physical_block: 5,
            iteration: 2,
        };
        let report = gated_residual::summarize(vec![(layer, sample, run().2)]).unwrap();
        let rms = |xs: &[f64]| (xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64).sqrt();
        for (branch, actual) in report[0].attention.iter().enumerate() {
            let channels = |xs: &[f64]| {
                xs.chunks_exact(width)
                    .flat_map(|x| &x[branch * d..][..d])
                    .copied()
                    .collect::<Vec<_>>()
            };
            let mut gate = channels(&gates);
            gate.sort_unstable_by(f64::total_cmp);
            let mut scale: Vec<_> = scales.chunks_exact(k).map(|x| x[branch]).collect();
            scale.sort_unstable_by(f64::total_cmp);
            assert_eq!(actual.branch, branch, "branch order must be stable");
            assert_eq!(actual.read.samples, b * t * d, "reads are per channel");
            assert_eq!(actual.write.samples, b * t, "writes are per token");
            assert_relative_eq!(actual.read.p50, gate[gate.len() / 2], epsilon = 1e-6);
            assert_relative_eq!(actual.write.p50, scale[scale.len() / 2], epsilon = 1e-6);
            assert_relative_eq!(
                actual.read.activation_rms,
                rms(&channels(&gated)),
                epsilon = 1e-6
            );
            assert_relative_eq!(
                actual.write.activation_rms,
                rms(&channels(&updates)),
                epsilon = 1e-6
            );
        }

        let grads = (input.square().sum().mul_scalar(0.23)
            + (after * floats(&dev, &probe, [b, t, width])).sum())
        .backward();
        let state_grad = read_floats(x.grad(&grads).unwrap());
        let gain_grad = read_floats(gain.val().grad(&grads).unwrap());
        for branch in state_grad.chunks_exact(d) {
            assert!(
                branch.iter().any(|g| g.abs() > 1e-3),
                "all token branches must learn"
            );
        }
        for branch in gain_grad.chunks_exact(d) {
            assert!(
                branch.iter().any(|g| g.abs() > 1e-4),
                "all branch gains must learn"
            );
        }
        let param_grads = GradientsParams::from_grads(grads, &gate);
        let actual = [state_grad, gain_grad].into_iter().chain(
            matrices
                .0
                .iter()
                .map(|(id, _)| read_floats(param_grads.get::<2>(*id).unwrap())),
        );
        for (operand, actual) in actual.enumerate() {
            assert!(
                actual.iter().any(|g| g.abs() > 1e-4),
                "zero gradient for operand {operand}"
            );
            let mut shifted = args[operand].to_vec();
            let evaluate = |shifted: &[f64]| {
                let mut args = args;
                args[operand] = shifted;
                objective(args)
            };
            let h = 1e-5;
            for (i, got) in actual.into_iter().enumerate() {
                let point = shifted[i];
                shifted[i] = point + h;
                let plus = evaluate(&shifted);
                shifted[i] = point - h;
                let minus = evaluate(&shifted);
                shifted[i] = point;
                assert_relative_eq!(
                    got,
                    (plus - minus) / (2.0 * h),
                    epsilon = 3e-6,
                    max_relative = 2e-4
                );
            }
        }
    }
}

fn config(branches: usize, layers: u32, loop_injection: Option<bool>) -> ModelConfig {
    let mut value = json!({
        "schema_version": 1,
        "family": if loop_injection.is_some() { "loop" } else { "dense" },
        "profile": "micro", "residual": "gated_branches", "branches": branches, "gate_rank": 3,
        "shape": {"d_model": 8, "n_q_heads": 2, "n_kv_heads": 1, "d_head": 4,
            "n_layers": layers, "context_length": 8, "mlp": {"hidden": 12}}
    });
    if let Some(reinject) = loop_injection {
        value["loop"] = json!({
            "prelude_layers": 1, "core_layers": 1, "coda_layers": 1, "train_loops": 3,
            "max_inference_loops": 4, "injection": if reinject { "reinject" } else { "none" },
            "injection_alpha": if reinject { 0.42 } else { 0.0 }
        });
    }
    ModelConfig::from_json_value(value).unwrap()
}

#[test]
fn widened_dense_and_reinjected_loop_match_scalar_decoder_and_collapse() {
    let dev = Device::flex();
    for k in [2, 4] {
        for (cfg, depth) in [
            (config(k, 2, None), None),
            (config(k, 3, Some(true)), Some(3)),
        ] {
            let model = Model::new(&cfg, &init(91), &dev).unwrap();
            let input = basic_input(&dev, depth);
            let (want, hidden) = reference_forward(&cfg, &Weights::new(&model), depth.unwrap_or(0));
            let plain = model.forward(input.clone()).unwrap();
            assert!(
                plain.residual_gate_summaries.is_empty(),
                "plain forward does not sample"
            );
            let output = model.forward_with_diagnostics(input.clone()).unwrap();
            let logits = read_floats(output.logits);
            assert_eq!(
                logits,
                read_floats(plain.logits),
                "sampling changed decoder output"
            );
            parity(&logits, &want);
            assert!(
                output.gate_summaries.is_empty(),
                "no standalone or duplicate pre-norm"
            );
            let expected = if depth.is_some() {
                vec![(0, 0), (1, 1), (1, 2), (1, 3), (2, 0)]
            } else {
                vec![(0, 0), (1, 0)]
            };
            let summaries = output.residual_gate_summaries;
            assert_eq!(
                summaries
                    .iter()
                    .map(|s| (s.layer.physical_block, s.layer.iteration))
                    .collect::<Vec<_>>(),
                expected,
                "diagnostics must use the logical layer, including shared applications"
            );
            for report in &summaries {
                for sublayer in [&report.attention, &report.mlp] {
                    assert_eq!(sublayer.len(), k, "every branch must be reported");
                    assert_ne!(
                        sublayer[0].write.p50, sublayer[1].write.p50,
                        "writes must distinguish branches"
                    );
                }
            }
            let last = summaries.last().unwrap();
            let captured = model
                .forward_with_capture(
                    input,
                    &CaptureRequest {
                        layers: vec![last.layer],
                        want_attention: false,
                        want_hidden: true,
                    },
                )
                .unwrap();
            assert_eq!(
                captured.residual_gate_summaries.len(),
                1,
                "only the requested application is sampled"
            );
            assert_eq!(
                captured.residual_gate_summaries[0].mlp[0].write.p50, last.mlp[0].write.p50,
                "capture and diagnostics should sample the same write"
            );
            let readout = captured.captures[0].hidden.clone().unwrap();
            assert_eq!(
                readout.dims(),
                [2, 4, 8],
                "capture exposes the branch mean, not flattened state"
            );
            parity(&read_floats(readout), &hidden);
        }
    }
}

#[test]
fn widened_loop_reuses_weights_and_matches_unrolled_gradients() {
    let dev = Device::flex().autodiff();
    let k = 4;
    let cfg = config(k, 3, Some(false));
    let shared = Model::new(&cfg, &init(11), &dev).unwrap();
    let weights = Weights::new(&shared);
    for r in [1, 3] {
        let source_path = |name: &str| {
            if let Some(rest) = name.strip_prefix("blocks.") {
                let (index, field) = rest.split_once('.').unwrap();
                let index = index.parse::<u32>().unwrap();
                let physical = if index == 0 {
                    0
                } else if index == r + 1 {
                    2
                } else {
                    1
                };
                format!("blocks.{physical}.{field}")
            } else {
                name.into()
            }
        };
        let cloned = Model::new(&config(k, r + 2, None), &init(31), &dev).unwrap();
        let cloned = weights.transplant(cloned, source_path);
        let a = shared.forward(basic_input(&dev, Some(r))).unwrap().logits;
        let b = cloned.forward(basic_input(&dev, None)).unwrap().logits;
        parity(&read_floats(a.clone()), &read_floats(b.clone()));
        let mut expected = BTreeMap::new();
        for (name, grad) in gradient_map(&cloned, b) {
            let total = expected
                .entry(source_path(&name))
                .or_insert_with(|| vec![0.0; grad.len()]);
            for (total, val) in total.iter_mut().zip(grad) {
                *total += val;
            }
        }
        for (name, values) in gradient_map(&shared, a) {
            parity(&values, &expected[&name]);
        }
    }

    // Fixed reinjection also sends gradients back through the reused prelude output.
    let cfg = config(k, 3, Some(true));
    let model = Model::new(&cfg, &init(11), &dev).unwrap();
    let logits = model.forward(basic_input(&dev, Some(3))).unwrap().logits;
    let gradients = gradient_map(&model, logits);
    let key = "blocks.0.attn_residual_gate.write";
    let (idx, &actual) = gradients[key]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .unwrap();
    let mut weights = Weights::new(&model);
    let h = 1e-5;
    weights.0.get_mut(key).unwrap()[idx] += h;
    let plus = reference_loss(&cfg, &weights, 3);
    weights.0.get_mut(key).unwrap()[idx] -= 2.0 * h;
    let minus = reference_loss(&cfg, &weights, 3);
    assert_relative_eq!(
        actual,
        (plus - minus) / (2.0 * h),
        epsilon = 1e-7,
        max_relative = 1e-3
    );
}

#[test]
fn widened_cache_matches_full_prefix_without_storing_branches() {
    cache_parity_batched(
        [2, 4].into_iter().flat_map(|k| {
            [
                (config(k, 2, None), None),
                (config(k, 3, Some(false)), Some(1)),
                (config(k, 3, Some(true)), Some(3)),
            ]
        }),
        &[3],
    );
    let device = Device::flex();
    let cfg = config(4, 3, Some(true));
    let model = Model::new(&cfg, &init(55), &device).unwrap();
    let tokens = token_tensor(&device, &TOKENS, [2, 4]);
    let positions = token_tensor(&device, &POSITIONS, [2, 4]);
    let state = model
        .embed_residual(
            tokens.clone(),
            &positions,
            &Tensor::ones([2, 1, 4, 4], &device),
            &mut [],
        )
        .unwrap();
    let embedding = read_floats(model.embed(tokens.clone()));
    assert_eq!(
        state.dims(),
        [2, 4, 4 * 8],
        "live state holds four d-wide streams"
    );
    assert_eq!(
        state.dtype(),
        DType::F32,
        "fixture uses four bytes per state element"
    );
    let bytes = state.dims().iter().product::<usize>() * state.dtype().size();
    assert_eq!(
        bytes,
        4 * embedding.len() * DType::F32.size(),
        "live branch state uses four times the baseline residual bytes"
    );
    let expected: Vec<_> = embedding
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|row| (0..4).flat_map(move |_| row.iter().copied()))
        .collect();
    assert_eq!(
        read_floats(state),
        expected,
        "embedding is copied into every branch per token"
    );
    let mut cache = KvCache::new(&cfg, 2, Some(3), DType::F32, &device).unwrap();
    model
        .forward_step(
            tokens,
            token_tensor(&device, &POSITIONS, [2, 4]),
            Tensor::ones([2, 4], &device),
            &mut cache,
            Some(3),
        )
        .unwrap();
    let (_, keys, values) = cache
        .layer(LogicalLayer {
            physical_block: 1,
            iteration: 3,
        })
        .unwrap();
    assert_eq!(
        keys.dims(),
        [2, 1, 4, 4],
        "cache stores projected keys, not branches"
    );
    assert_eq!(
        values.dims(),
        keys.dims(),
        "keys and values have equal shape"
    );
    let expected_bytes = 2 * 5 * keys.dims().iter().product::<usize>() * DType::F32.size();
    assert_eq!(
        cache.bytes(),
        expected_bytes,
        "only K/V for five logical applications allocate cache bytes"
    );
}
