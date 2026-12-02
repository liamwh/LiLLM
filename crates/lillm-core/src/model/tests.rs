#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, HashMap, HashSet};

use approx::assert_relative_eq;
use burn::module::ModuleMapper;
use burn::optim::GradientsParams;
use burn::tensor::TensorData;
use proptest::prelude::*;
use proptest::test_runner::{RngAlgorithm, RngSeed};

use crate::config::{Activation, RopeLayout};
use crate::loss::masked_cross_entropy;
use crate::reference::{self, AttentionShape};
use crate::registry::parameter_layout;

use super::attention::attention;
use super::rope::rope;
use super::*;

mod bf16;
mod widened_residual;

const TOKENS: [i32; 8] = [21, 33, 497, 4, 44, 63, 93, 5];
const POSITIONS: [i32; 8] = [0, 1, 2, 0, 4, 5, 6, 7];
const TARGETS: [i32; 8] = [33, 497, 4, 4, 63, 93, 5, 121];
const LOSS_MASK: [bool; 8] = [true, true, true, false, true, true, true, true];

fn token_tensor(device: &Device, ids: &[i32], dims: [usize; 2]) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), dims), device)
}

fn mask_tensor<const D: usize>(
    device: &Device,
    mask: &[bool],
    dims: [usize; D],
) -> Tensor<D, Bool> {
    Tensor::from_data(TensorData::new(mask.to_vec(), dims), device)
}

fn floats<const D: usize>(device: &Device, data: &[f64], shape: [usize; D]) -> Tensor<D> {
    Tensor::from_data(
        TensorData::new(data.iter().map(|&x| x as f32).collect(), shape),
        device,
    )
}

fn read_floats<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

fn parity(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (&a, &b) in got.iter().zip(want) {
        assert_relative_eq!(a, b, epsilon = 1e-5, max_relative = 1e-4);
    }
}

fn micro() -> ModelConfig {
    ModelConfig::profile_preset("micro").unwrap()
}

fn loop_config(injection: bool) -> ModelConfig {
    let inject = if injection {
        "injection=\"reinject\"\ninjection_alpha=0.13\ninjection_learned=true"
    } else {
        "injection=\"none\""
    };
    ModelConfig::from_toml_str(&format!("schema_version=1\nfamily=\"loop\"\nprofile=\"micro\"\n[loop]\nprelude_layers=1\ncore_layers=2\ncoda_layers=1\nmax_inference_loops=8\ntrain_loops=3\n{inject}")).unwrap()
}

fn dense_config(layers: u32, tied: bool) -> ModelConfig {
    ModelConfig::from_toml_str(&format!("schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n[shape]\nn_layers={layers}\n[embeddings]\ntied={tied}")).unwrap()
}

fn init(seed: u64) -> InitConfig {
    InitConfig {
        seed,
        ..InitConfig::default()
    }
}

fn gated(cfg: &ModelConfig) -> ModelConfig {
    let mut value = serde_json::to_value(cfg).unwrap();
    value["pre_norm"] = "gated".into();
    value["gate_rank"] = 3.into();
    ModelConfig::from_json_value(value).unwrap()
}

fn mask_values() -> Vec<bool> {
    (0..2)
        .flat_map(|b| {
            (0..4)
                .flat_map(move |t| (0..4).map(move |k| k <= t && (b == 1 || (k == 3) == (t == 3))))
        })
        .collect()
}

fn basic_input(device: &Device, loops: Option<u32>) -> ForwardInput {
    ForwardInput {
        token_ids: token_tensor(device, &TOKENS, [2, 4]),
        position_ids: token_tensor(device, &POSITIONS, [2, 4]),
        attention_mask: mask_tensor(device, &mask_values(), [2, 1, 4, 4]),
        loop_count: loops,
    }
}

#[derive(Default, Clone)]
struct Weights(BTreeMap<String, Vec<f64>>);

impl Weights {
    fn new(model: &Model) -> Self {
        struct CaptureWeights(HashMap<ParamId, String>, Weights);
        impl ModuleVisitor for CaptureWeights {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let path = self.0.remove(&param.id).unwrap();
                self.1.0.insert(path, read_floats(param.val()));
            }
        }
        let mut visitor = CaptureWeights(
            model
                .parameter_paths()
                .into_iter()
                .map(|p| (p.id, p.path))
                .collect(),
            Self::default(),
        );
        model.visit(&mut visitor);
        assert!(visitor.0.is_empty());
        visitor.1
    }

    fn transplant(&self, model: Model, source_path: impl Fn(&str) -> String) -> Model {
        struct CopyWeights<'a> {
            values: std::vec::IntoIter<&'a Vec<f64>>,
        }
        impl ModuleMapper for CopyWeights<'_> {
            fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
                let old = p.val();
                Param::from_tensor(floats(
                    &old.device(),
                    self.values.next().unwrap(),
                    old.dims(),
                ))
            }
        }
        let values = model
            .parameter_paths()
            .iter()
            .map(|p| &self.0[&source_path(&p.path)])
            .collect::<Vec<_>>();
        model.map(&mut CopyWeights {
            values: values.into_iter(),
        })
    }
}

fn gradient_map(model: &Model, logits: Tensor<3>) -> BTreeMap<String, Vec<f64>> {
    let dev = logits.device();
    let grad = GradientsParams::from_grads(loss(logits, &dev).backward(), model);
    model
        .parameter_paths()
        .into_iter()
        .map(|p| {
            let g = if p.shape.len() == 1 {
                read_floats(grad.get::<1>(p.id).unwrap())
            } else {
                read_floats(grad.get::<2>(p.id).unwrap())
            };
            (p.path, g)
        })
        .collect()
}

fn loss(logits: Tensor<3>, dev: &Device) -> Tensor<1> {
    let targets = token_tensor(dev, &TARGETS, [2, 4]);
    let valid = mask_tensor(dev, &LOSS_MASK, [2, 4]);
    masked_cross_entropy(logits, targets, valid).unwrap().loss
}

fn reference_logits(cfg: &ModelConfig, weights: &Weights, loops: u32) -> Vec<f64> {
    reference_forward(cfg, weights, loops).0
}

fn reference_forward(cfg: &ModelConfig, weights: &Weights, loops: u32) -> (Vec<f64>, Vec<f64>) {
    let w = &weights.0;
    let s = cfg.shape();
    let [b, t, d] = [2, 4, s.d_model];
    let (hq, hk, dh, eps) = (s.n_q_heads, s.n_kv_heads, s.d_head, cfg.norm().epsilon);
    let embed = |token: &i32| &w["token_embd"][*token as usize * d..(*token as usize + 1) * d];
    let branches = cfg.branches().unwrap_or(1);
    let mut hidden: Vec<f64> = TOKENS
        .iter()
        .flat_map(|token| (0..branches).flat_map(move |_| embed(token)))
        .copied()
        .collect();
    let mask: Vec<_> = mask_values()
        .into_iter()
        .map(|allowed| if allowed { 0.0 } else { f64::NEG_INFINITY })
        .collect();
    let block = |layer, x: &mut [f64]| {
        let weight = |name: &str| w[&format!("blocks.{layer}.{name}")].as_slice();
        let read = |x: &[f64], sublayer: &str| {
            let gain = weight(&format!("{sublayer}_norm"));
            match (cfg.branches(), cfg.gate_rank()) {
                (Some(k), Some(r)) => {
                    let prefix = format!("{sublayer}_residual_gate");
                    let (input, scales, _, _) = widened_residual::oracle_read(
                        x,
                        gain,
                        weight(&format!("{prefix}.read.down")),
                        weight(&format!("{prefix}.read.up")),
                        weight(&format!("{prefix}.write")),
                        [k, d, r],
                        eps,
                    );
                    (input, Some(scales))
                }
                (None, Some(r)) => (
                    reference::gated_norm(
                        x,
                        gain,
                        eps,
                        weight(&format!("{sublayer}_norm_gate.down")),
                        weight(&format!("{sublayer}_norm_gate.up")),
                        r,
                    )
                    .unwrap(),
                    None,
                ),
                (_, None) => (reference::rms_norm(x, gain, eps).unwrap(), None),
            }
        };
        let write = |x: &mut [f64], y: Vec<f64>, scale: Option<Vec<f64>>| {
            if let Some(scale) = scale {
                for (i, dst) in x.chunks_exact_mut(d).enumerate() {
                    let src = &y[i / branches * d..][..d];
                    for (dst, src) in dst.iter_mut().zip(src) {
                        *dst += scale[i] * src;
                    }
                }
            } else {
                for (dst, src) in x.iter_mut().zip(y) {
                    *dst += src;
                }
            }
        };
        let (norm, scale) = read(x, "attn");
        let projection = |heads, name, qk: Option<&str>| {
            let raw = reference::linear(&norm, weight(name), d, heads * dh).unwrap();
            let mut split = Vec::with_capacity(raw.len());
            for b in 0..b {
                for h in 0..heads {
                    for pos in 0..t {
                        let at = ((b * t + pos) * heads + h) * dh;
                        let row = &raw[at..at + dh];
                        if let Some(qk) = qk {
                            let scale = w.get(&format!("blocks.{layer}.{qk}"));
                            let normalized =
                                scale.map(|scale| reference::rms_norm(row, scale, eps).unwrap());
                            split.extend(
                                reference::rope(
                                    normalized.as_deref().unwrap_or(row),
                                    i64::from(POSITIONS[b * t + pos]),
                                    s.attention.rope_layout,
                                    s.attention.rope_base,
                                )
                                .unwrap(),
                            );
                        } else {
                            split.extend_from_slice(row);
                        }
                    }
                }
            }
            split
        };
        let q = projection(hq, "attn_q", Some("attn_q_norm"));
        let k = projection(hk, "attn_k", Some("attn_k_norm"));
        let v = projection(hk, "attn_v", None);
        let shape = AttentionShape {
            batch: b,
            query_heads: hq,
            kv_heads: hk,
            queries: t,
            keys: t,
            head_dim: dh,
        };
        let a = reference::gqa_attention(&q, &k, &v, &mask, shape).unwrap();
        let projected = reference::linear(&a.values, weight("attn_output"), d, d).unwrap();
        write(x, projected, scale);
        let (norm, scale) = read(x, "ffn");
        let up = weight("ffn_up");
        let down = weight("ffn_down");
        let f = s.mlp.hidden;
        let ff = match s.mlp.activation {
            Activation::Relu2 => reference::relu2(&norm, up, down, d, f),
            Activation::Swiglu => reference::swiglu(&norm, weight("ffn_gate"), up, down, d, f),
        }
        .unwrap();
        write(x, ff, scale);
    };
    if let Some(lp) = cfg.recurrence() {
        for l in 0..lp.prelude_layers {
            block(l, &mut hidden);
        }
        let prelude = hidden.clone();
        let core_end = lp.prelude_layers + lp.core_layers;
        for iteration in 1..=loops {
            if iteration > 1 && lp.injection == Injection::Reinject {
                let alpha = w
                    .get("loop_injection_alpha")
                    .map_or(lp.injection_alpha, |a| a[0]);
                for (h, p) in hidden.iter_mut().zip(&prelude) {
                    *h += alpha * p;
                }
            }
            for l in lp.prelude_layers..core_end {
                block(l, &mut hidden);
            }
        }
        for l in core_end..s.n_layers {
            block(l, &mut hidden);
        }
    } else {
        for l in 0..s.n_layers {
            block(l, &mut hidden);
        }
    }
    let projection = if cfg.embeddings().tied {
        "token_embd"
    } else {
        "output"
    };
    let collapsed: Vec<_> = hidden
        .chunks_exact(branches * d)
        .flat_map(|token| {
            (0..d).map(move |channel| {
                token[channel..].iter().step_by(d).sum::<f64>() / branches as f64
            })
        })
        .collect();
    let normalized = reference::rms_norm(&collapsed, &w["final_norm"], eps).unwrap();
    (
        reference::linear(&normalized, &w[projection], d, s.vocab_size).unwrap(),
        collapsed,
    )
}

fn reference_loss(cfg: &ModelConfig, weights: &Weights, loops: u32) -> f64 {
    reference::cross_entropy(
        &reference_logits(cfg, weights, loops),
        &TARGETS.map(i64::from),
        &LOSS_MASK,
        cfg.shape().vocab_size,
    )
    .unwrap()
    .loss
}

#[test]
fn primitive_math_and_empty_attention_rows() {
    let dev = Device::flex();
    let x = [
        1.0, 2.0, -3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1e30, -2e30, 3e30, 4e30,
    ];
    let gamma = [0.5, 1.0, 2.0, 3.0];
    let actual = rms_norm(floats(&dev, &x, [1, 3, 4]), floats(&dev, &gamma, [4]), 1e-5);
    parity(
        &read_floats(actual),
        &reference::rms_norm(&x, &gamma, 1e-5).unwrap(),
    );
    let input = &x[..4];
    for layout in [RopeLayout::Adjacent, RopeLayout::SplitHalf] {
        let t = floats(&dev, input, [1, 1, 1, 4]);
        let rot = |x, p| {
            rope(
                x,
                &RopeAngles::new(token_tensor(&dev, &[p], [1, 1]), 4, 10_000.0),
                layout,
            )
        };
        assert_eq!(read_floats(rot(t.clone(), 0)), input);
        parity(
            &read_floats(rot(t.clone(), 7)),
            &reference::rope(input, 7, layout, 10_000.0).unwrap(),
        );
        let dot = |a: Tensor<4>, b: Tensor<4>| f64::from((a * b).sum().into_scalar::<f32>());
        assert_relative_eq!(
            dot(rot(t.clone(), 6), rot(t.clone(), 9)),
            dot(t.clone(), rot(t, 3)),
            epsilon = 1e-5,
            max_relative = 1e-4,
        );
    }
    let q = [
        0.3, 1.2, -0.5, 0.7, 1.4, 0.4, 1.3, -2., 3., -5., 4., 1., 2., 0., 8., -7.,
    ];
    let k = [1., 0., 0., 3., 0., -1., 0.1, 2.];
    let v = [5., 4., 12., 11., 10., -20., 20., -7.];
    let allowed = [true, true, false, false];
    let shape = AttentionShape {
        batch: 1,
        query_heads: 4,
        kv_heads: 2,
        queries: 2,
        keys: 2,
        head_dim: 2,
    };
    let want = reference::gqa_attention(
        &q,
        &k,
        &v,
        &[0., 0., f64::NEG_INFINITY, f64::NEG_INFINITY],
        shape,
    )
    .unwrap();
    let (got, probs) = attention(
        floats(&dev, &q, [1, 4, 2, 2]),
        floats(&dev, &k, [1, 2, 2, 2]),
        floats(&dev, &v, [1, 2, 2, 2]),
        mask_tensor(&dev, &allowed, [1, 1, 2, 2]),
        true,
        MatmulPrecision::Standard,
    );
    let got = read_floats(got);
    assert_eq!(&got[8..], &[0.0; 8]);
    parity(&got, &want.values);
    parity(&read_floats(probs.unwrap()), &want.probabilities);
}

#[test]
fn all_masked_attention_has_zero_output_and_gradients() {
    let dev = Device::flex().autodiff();
    let tensor = |data: [f64; 4]| floats(&dev, &data, [1, 1, 2, 2]).require_grad();
    let q = tensor([0.3, 1.2, -0.5, 0.7]);
    let k = tensor([1.0, 0.0, 0.0, 3.0]);
    let v = tensor([5.0, 4.0, 12.0, 11.0]);
    let mask = mask_tensor(&dev, &[false; 4], [1, 1, 2, 2]);
    let out = attention(
        q.clone(),
        k.clone(),
        v.clone(),
        mask,
        false,
        MatmulPrecision::Standard,
    )
    .0;
    assert_eq!(read_floats(out.clone()), [0.0; 4]);
    let grads = out.sum().backward();
    for tensor in [q, k, v] {
        assert_eq!(read_floats(tensor.grad(&grads).unwrap()), [0.0; 4]);
    }
}

#[test]
fn cpu_logits_embeddings_and_both_mlps_match_f64() {
    let dev = Device::flex();
    let qwen = ModelConfig::from_toml_str("schema_version=1\nprofile=\"micro\"\nfamily=\"qwen-compatible\"\n[shape.mlp]\nhidden=88\n[embeddings]\ntied=false").unwrap();
    for cfg in [micro(), qwen, loop_config(true)] {
        let model = Model::new(&cfg, &init(91), &dev).unwrap();
        let w = Weights::new(&model);
        let x = read_floats(model.embed(token_tensor(&dev, &TOKENS, [2, 4])));
        let d = cfg.shape().d_model;
        for (row, token) in x.chunks_exact(d).zip(TOKENS) {
            let at = token as usize * d;
            assert_eq!(row, &w.0["token_embd"][at..at + d]);
        }
        let loops = cfg.recurrence().map(|_| 3);
        let actual = model.forward(basic_input(&dev, loops)).unwrap();
        assert!(actual.loop_deltas.is_empty() && actual.captures.is_empty());
        parity(
            &read_floats(actual.logits),
            &reference_logits(&cfg, &w, loops.unwrap_or(0)),
        );
    }
}

#[test]
fn gated_norm_full_model_matches_f64_and_captures_both_reads_by_logical_layer() {
    let dev = Device::flex();
    for base in [micro(), loop_config(true)] {
        let cfg = gated(&base);
        let loops = cfg.recurrence().map(|_| 3);
        let model = Model::new(&cfg, &init(91), &dev).unwrap();
        let plain = model.forward(basic_input(&dev, loops)).unwrap();
        assert!(plain.gate_summaries.is_empty());
        let got = read_floats(plain.logits);
        parity(
            &got,
            &reference_logits(&cfg, &Weights::new(&model), loops.unwrap_or(0)),
        );
        let input = basic_input(&dev, loops);
        let output = model.forward_with_diagnostics(input.clone()).unwrap();
        assert_eq!(read_floats(output.logits), got);
        let expected = if loops.is_some() {
            vec![
                (0, 0),
                (1, 1),
                (2, 1),
                (1, 2),
                (2, 2),
                (1, 3),
                (2, 3),
                (3, 0),
            ]
        } else {
            vec![(0, 0), (1, 0)]
        };
        assert_eq!(
            output
                .gate_summaries
                .iter()
                .map(|report| (report.layer.physical_block, report.layer.iteration))
                .collect::<Vec<_>>(),
            expected,
        );
        for layer in &output.gate_summaries {
            for summary in [&layer.attention, &layer.mlp] {
                assert_eq!(summary.samples, 2 * 4 * 16);
                assert!((0.4..0.6).contains(&summary.p50));
                assert!(summary.p05 <= summary.p50 && summary.p50 <= summary.p95);
                assert_eq!(summary.saturation_fraction, 0.0);
                assert!(summary.activation_rms > 0.0);
            }
        }
        let chosen = output.gate_summaries.last().unwrap();
        let captured = model
            .forward_with_capture(
                input,
                &CaptureRequest {
                    layers: vec![chosen.layer],
                    ..CaptureRequest::default()
                },
            )
            .unwrap();
        assert_eq!(captured.gate_summaries.len(), 1);
        assert_eq!(captured.gate_summaries[0].layer, chosen.layer);
        assert_eq!(captured.gate_summaries[0].mlp.p95, chosen.mlp.p95);
    }
}

#[test]
fn causal_and_segment_isolation_with_capture() {
    let dev = Device::flex();
    for (cfg, loops) in [(micro(), None), (loop_config(true), Some(3))] {
        let model = Model::new(&cfg, &init(71), &dev).unwrap();
        let run = |tokens: &[i32], mask: &[bool]| {
            model
                .forward(ForwardInput {
                    token_ids: token_tensor(&dev, tokens, [1, 6]),
                    position_ids: token_tensor(&dev, &[0, 1, 2, 0, 1, 2], [1, 6]),
                    attention_mask: mask_tensor(&dev, mask, [1, 1, 6, 6]),
                    loop_count: loops,
                })
                .unwrap()
                .logits
        };
        let a = [3, 4, 5, 6, 7, 8];
        let v = cfg.shape().vocab_size;
        let mask = [true; 36];
        parity(
            &read_floats(run(&a, &mask))[..5 * v],
            &read_floats(run(&[3, 4, 5, 6, 7, 9], &mask))[..5 * v],
        );
        let mask: Vec<_> = (0..6)
            .flat_map(|i| (0..6).map(move |j| i / 3 == j / 3))
            .collect();
        parity(
            &read_floats(run(&a, &mask))[3 * v..],
            &read_floats(run(&[11, 12, 13, 6, 7, 8], &mask))[3 * v..],
        );
    }
    let model = Model::new(&loop_config(true), &init(71), &dev.clone().autodiff()).unwrap();
    let layer = LogicalLayer {
        physical_block: 1,
        iteration: 2,
    };
    let capture = CaptureRequest {
        layers: vec![layer],
        want_attention: true,
        want_hidden: true,
    };
    assert!(matches!(
        model.forward_with_capture(basic_input(&dev, Some(3)), &capture),
        Err(ModelError::CaptureAutodiff)
    ));
    let output = model
        .valid()
        .forward_with_capture(basic_input(&dev, Some(3)), &capture)
        .unwrap();
    assert_eq!(output.captures.len(), 1);
    let entry = &output.captures[0];
    assert_eq!(entry.layer, layer);
    assert_eq!(entry.attention.as_ref().unwrap().dims(), [2, 4, 4, 4]);
    assert_eq!(entry.hidden.as_ref().unwrap().dims(), [2, 4, 48]);
    assert!(matches!(
        model
            .valid()
            .forward_with_capture(basic_input(&dev, Some(1)), &capture),
        Err(ModelError::CaptureLayer(_))
    ));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA execution requires the shared GPU lease and electricity accounting"]
fn cuda_fp32_dense_forward_and_backward_parity() {
    let cpu = Device::flex().autodiff();
    let gpu = Device::cuda(0).autodiff();
    let cfg = micro();
    let cpu_model = Model::new(&cfg, &init(27), &cpu).unwrap();
    let weights = Weights::new(&cpu_model);
    let gpu_model = weights.transplant(Model::new(&cfg, &init(27), &gpu).unwrap(), str::to_owned);
    let cpu_logits = cpu_model.forward(basic_input(&cpu, None)).unwrap().logits;
    let gpu_logits = gpu_model.forward(basic_input(&gpu, None)).unwrap().logits;
    parity(
        &read_floats(gpu_logits.clone()),
        &reference_logits(&cfg, &weights, 0),
    );
    let cpu_grad = gradient_map(&cpu_model, cpu_logits);
    let gpu_grad = gradient_map(&gpu_model, gpu_logits);
    assert_eq!(
        cpu_grad.keys().collect::<Vec<_>>(),
        gpu_grad.keys().collect::<Vec<_>>()
    );
    for (name, expected) in &cpu_grad {
        let actual = &gpu_grad[name];
        assert_eq!(actual.len(), expected.len(), "gradient shape: {name}");
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert_relative_eq!(actual, expected, epsilon = 2e-5, max_relative = 2e-3);
        }
    }
}

#[test]
fn micro_all_parameter_gradients_and_central_differences() {
    let dev = Device::flex().autodiff();
    let cfg = micro();
    let model = Model::new(&cfg, &init(27), &dev).unwrap();
    let g = gradient_map(
        &model,
        model.forward(basic_input(&dev, None)).unwrap().logits,
    );
    let w = Weights::new(&model);
    let valid = model.valid();
    let valid_dev = valid.token_embd.val().device();
    let mut groups = HashSet::new();
    for p in parameter_layout(&cfg).unwrap() {
        let grad = &g[&p.name];
        assert!(
            grad.iter().all(|v| v.is_finite()) && grad.iter().any(|v| *v != 0.0),
            "{}",
            p.name
        );
        if !groups.insert(p.kind as u8) {
            continue;
        }
        let (index, &actual) = grad
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        let perturb = |delta| {
            let mut w = w.clone();
            w.0.get_mut(&p.name).unwrap()[index] += delta;
            w
        };
        let delta_f64 = 1e-5;
        let central_f64 = (reference_loss(&cfg, &perturb(delta_f64), 0)
            - reference_loss(&cfg, &perturb(-delta_f64), 0))
            / (2.0 * delta_f64);
        assert_relative_eq!(actual, central_f64, epsilon = 1e-5, max_relative = 1e-4);
        let tensor_loss = |delta| {
            let model = perturb(delta).transplant(valid.clone(), str::to_owned);
            f64::from(
                loss(
                    model.forward(basic_input(&valid_dev, None)).unwrap().logits,
                    &valid_dev,
                )
                .into_scalar::<f32>(),
            )
        };
        let delta_f32 = 2e-3;
        let central_f32 = (tensor_loss(delta_f32) - tensor_loss(-delta_f32)) / (2.0 * delta_f32);
        assert_relative_eq!(actual, central_f32, epsilon = 2e-4, max_relative = 3e-3);
    }
    assert_eq!(groups.len(), 4);
}

#[test]
fn tied_gradient_is_input_plus_output() {
    let dev = Device::flex().autodiff();
    let tied = Model::new(&micro(), &init(19), &dev).unwrap();
    let untied = Model::new(&dense_config(2, false), &init(20), &dev).unwrap();
    let untied = Weights::new(&tied).transplant(untied, |p| {
        if p == "output" {
            "token_embd".into()
        } else {
            p.into()
        }
    });
    let a = tied.forward(basic_input(&dev, None)).unwrap().logits;
    let b = untied.forward(basic_input(&dev, None)).unwrap().logits;
    parity(&read_floats(a.clone()), &read_floats(b.clone()));
    let ga = gradient_map(&tied, a);
    let gb = gradient_map(&untied, b);
    let added: Vec<_> = gb["token_embd"]
        .iter()
        .zip(&gb["output"])
        .map(|(a, b)| a + b)
        .collect();
    parity(&ga["token_embd"], &added);
}

#[test]
fn loop_unroll_forward_matches_and_shared_grads_sum() {
    let dev = Device::flex().autodiff();
    let cfg = loop_config(false);
    let model = Model::new(&cfg, &init(11), &dev).unwrap();
    let w = Weights::new(&model);
    let map_path = |name: &str, r: u32| {
        if let Some(rest) = name.strip_prefix("blocks.") {
            let (id, field) = rest.split_once('.').unwrap();
            let i = id.parse::<u32>().unwrap();
            let physical = match i {
                0 => 0,
                i if i == 2 * r + 1 => 3,
                i => 1 + (i - 1) % 2,
            };
            format!("blocks.{physical}.{field}")
        } else {
            name.into()
        }
    };
    let paths = model.parameter_paths();
    for r in [1, 3] {
        let dense = Model::new(&dense_config(2 * r + 2, true), &init(18), &dev).unwrap();
        let dense = w.transplant(dense, |p| map_path(p, r));
        let a = model
            .forward_with_diagnostics(basic_input(&dev, Some(r)))
            .unwrap();
        assert_eq!(a.loop_deltas.len(), r as usize);
        for (i, d) in a.loop_deltas.into_iter().enumerate() {
            assert_eq!(d.iteration, i as u32 + 1);
            assert!(d.rel_l2_delta.into_scalar::<f32>() > 0.0);
            assert!(d.cosine.into_scalar::<f32>().abs() <= 1.0001);
        }
        let b = dense.forward(basic_input(&dev, None)).unwrap();
        parity(
            &read_floats(a.logits.clone()),
            &read_floats(b.logits.clone()),
        );
        let a = gradient_map(&model, a.logits);
        let b = gradient_map(&dense, b.logits);
        let mut collapsed = BTreeMap::new();
        for (path, g) in b {
            let sum = collapsed
                .entry(map_path(&path, r))
                .or_insert_with(|| vec![0.0; g.len()]);
            for (s, g) in sum.iter_mut().zip(g) {
                *s += g;
            }
        }
        if r == 3 {
            let path = "blocks.1.attn_q";
            let (at, &grad) = a[path]
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap();
            let f = |delta| {
                let mut weights = w.clone();
                weights.0.get_mut(path).unwrap()[at] += delta;
                reference_loss(&cfg, &weights, r)
            };
            let e = 1e-5;
            assert_relative_eq!(
                grad,
                (f(e) - f(-e)) / (2.0 * e),
                epsilon = 1e-5,
                max_relative = 1e-4
            );
        }
        for (path, g) in a {
            parity(&g, &collapsed[&path]);
        }
        assert_eq!(paths, model.parameter_paths());
    }
}

#[test]
fn a_shared_weight_update_reduces_loop_fixture_loss() {
    let dev = Device::flex().autodiff();
    let cfg = loop_config(true);
    let model = Model::new(&cfg, &init(120), &dev).unwrap();
    let evaluate = |model: &Model| {
        loss(
            model.forward(basic_input(&dev, Some(3))).unwrap().logits,
            &dev,
        )
    };
    let before = evaluate(&model);
    let baseline = before.clone().into_scalar::<f32>();
    let grads = GradientsParams::from_grads(before.backward(), &model);
    struct Step(GradientsParams, HashSet<ParamId>);
    impl ModuleMapper for Step {
        fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
            assert!(self.1.insert(p.id));
            let grad = self.0.get::<D>(p.id).unwrap().to_device(&p.val().device());
            Param::from_tensor((p.val() - grad.mul_scalar(0.01)).detach())
        }
    }
    let n = model.parameter_paths().len();
    let mut step = Step(grads, HashSet::new());
    let updated = model.map(&mut step);
    assert_eq!(step.1.len(), n);
    assert!(evaluate(&updated).into_scalar::<f32>() < baseline);
}

#[test]
fn learned_injection_gradient_matches_f64_and_tensor_difference() {
    let dev = Device::flex().autodiff();
    let cfg = loop_config(true);
    let model = Model::new(&cfg, &init(57), &dev).unwrap();
    let g = gradient_map(
        &model,
        model.forward(basic_input(&dev, Some(3))).unwrap().logits,
    );
    let actual = g["loop_injection_alpha"][0];
    assert!(actual.abs() > 1e-7);
    let w = Weights::new(&model);
    let perturb = |delta| {
        let mut w = w.clone();
        w.0.get_mut("loop_injection_alpha").unwrap()[0] += delta;
        w
    };
    let e = 1e-5;
    let want =
        (reference_loss(&cfg, &perturb(e), 3) - reference_loss(&cfg, &perturb(-e), 3)) / (2.0 * e);
    assert_relative_eq!(actual, want, epsilon = 1e-5, max_relative = 1e-4);
    let valid = model.valid();
    let dev = valid.token_embd.val().device();
    let f = |eps| {
        let m = perturb(eps).transplant(valid.clone(), str::to_owned);
        f64::from(
            loss(m.forward(basic_input(&dev, Some(3))).unwrap().logits, &dev).into_scalar::<f32>(),
        )
    };
    let e = 2e-3;
    assert_relative_eq!(
        actual,
        (f(e) - f(-e)) / (2.0 * e),
        epsilon = 2e-4,
        max_relative = 3e-3
    );
    let z = Tensor::zeros([1, 1, 2], &dev);
    let delta = loop_delta(1, z.clone(), z);
    assert_eq!(delta.cosine.into_scalar::<f32>(), 0.0);
    assert_eq!(delta.rel_l2_delta.into_scalar::<f32>(), 0.0);
}

#[test]
fn cache_parity_batched_prefill_and_incremental() {
    cache_parity_batched(
        [
            (micro(), None),
            (loop_config(false), Some(1)),
            (loop_config(true), Some(3)),
        ],
        &[1, 5, 17],
    );
}

#[test]
fn gated_norm_cache_parity_batched_prefill_and_incremental() {
    cache_parity_batched(
        [
            (gated(&micro()), None),
            (gated(&loop_config(true)), Some(3)),
        ],
        &[3],
    );
}

fn cache_parity_batched(
    configs: impl IntoIterator<Item = (ModelConfig, Option<u32>)>,
    prompts: &[usize],
) {
    let dev = Device::flex();
    for (cfg, r) in configs {
        let model = Model::new(&cfg, &init(55), &dev).unwrap();
        let v = cfg.shape().vocab_size;
        for &prompt in prompts {
            let mut cache = KvCache::new(&cfg, 2, r, DType::F32, &dev).unwrap();
            for t in [prompt, prompt + 1, prompt + 2] {
                let start = cache.cache_len();
                let ids: Vec<i32> = (0..2)
                    .flat_map(|b| (0..t).map(move |i| (19 + 31 * b + 7 * i) as i32))
                    .collect();
                let pos: Vec<i32> = (0..2)
                    .flat_map(|b| (0..t).map(move |i| (b * 13 + i) as i32))
                    .collect();
                let pad: Vec<_> = (0..2)
                    .flat_map(|b| (0..t).map(move |i| b == 0 || i > 0))
                    .collect();
                let mask: Vec<_> = (0..2)
                    .flat_map(|b| (0..t).flat_map(move |_| (0..t).map(move |i| b == 0 || i > 0)))
                    .collect();
                let full = model
                    .forward(ForwardInput {
                        token_ids: token_tensor(&dev, &ids, [2, t]),
                        position_ids: token_tensor(&dev, &pos, [2, t]),
                        attention_mask: mask_tensor(&dev, &mask, [2, 1, t, t]),
                        loop_count: r,
                    })
                    .unwrap();
                let tail =
                    |xs: &[i32]| [xs[start..t].to_vec(), xs[t + start..2 * t].to_vec()].concat();
                let got = model
                    .forward_step(
                        token_tensor(&dev, &tail(&ids), [2, t - start]),
                        token_tensor(&dev, &tail(&pos), [2, t - start]),
                        mask_tensor(&dev, &pad, [2, t]),
                        &mut cache,
                        r,
                    )
                    .unwrap();
                let got = read_floats(got);
                let want = read_floats(full.logits);
                parity(&got[..(t - start) * v], &want[start * v..t * v]);
                parity(&got[(t - start) * v..], &want[(t + start) * v..]);
                assert_eq!(cache.cache_len(), t);
                assert!(cache.bytes() > 0);
            }
            if r == Some(3) {
                let (phase, k1, v1) = cache
                    .layer(LogicalLayer {
                        physical_block: 1,
                        iteration: 1,
                    })
                    .unwrap();
                let (_, k2, v2) = cache
                    .layer(LogicalLayer {
                        physical_block: 1,
                        iteration: 2,
                    })
                    .unwrap();
                assert_eq!(phase, LayerPhase::Core);
                assert_ne!(read_floats(k1), read_floats(k2));
                assert_ne!(read_floats(v1), read_floats(v2));
                let ids = token_tensor(&dev, &[1, 1], [2, 1]);
                let pos = token_tensor(&dev, &[0, 0], [2, 1]);
                let mask = Tensor::ones([2, prompt + 3], &dev);
                assert!(matches!(
                    model.forward_step(ids, pos, mask, &mut cache, Some(2)),
                    Err(ModelError::Cache(KvCacheError::Mismatch))
                ));
                let mut key = cache.key().clone();
                key.loop_count = Some(2);
                assert_eq!(cache.check_key(&key), Err(KvCacheError::Mismatch));
                assert_eq!(cache.cache_len(), prompt + 2);
            }
            cache.reset();
            assert_eq!((cache.cache_len(), cache.bytes()), (0, 0));
        }
    }
}

#[test]
fn packed_cache_mask_and_rejected_append_leave_prefix_intact() {
    let dev = Device::flex();
    let cfg = loop_config(false);
    let model = Model::new(&cfg, &init(44), &dev).unwrap();
    let r = Some(3);
    let mut cache = KvCache::new(&cfg, 2, r, DType::F32, &dev).unwrap();
    let full = basic_input(&dev, r);
    let want = model.forward(full.clone()).unwrap().logits;
    let slice = |input: &ForwardInput, t0, n| {
        (
            input.token_ids.clone().narrow(1, t0, n),
            input.position_ids.clone().narrow(1, t0, n),
            input
                .attention_mask
                .clone()
                .narrow(2, t0, n)
                .narrow(3, 0, t0 + n),
        )
    };
    let (a, p, m) = slice(&full, 0, 3);
    model
        .forward_step_with_mask(a, p, m, &mut cache, r)
        .unwrap();
    let (a, p, m) = slice(&full, 3, 1);
    let bad = token_tensor(&dev, &[-1, -1], [2, 1]);
    assert!(matches!(
        model.forward_step_with_mask(bad, p.clone(), m.clone(), &mut cache, r),
        Err(ModelError::Index)
    ));
    assert_eq!(cache.cache_len(), 3);
    let got = model
        .forward_step_with_mask(a, p, m, &mut cache, r)
        .unwrap();
    parity(&read_floats(got), &read_floats(want.narrow(1, 3, 1)));
}

#[test]
fn cache_key_shape_limit_and_nondefault_storage_dtype() {
    let dev = Device::flex();
    let cfg = ModelConfig::from_toml_str(
        "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n[shape]\ncontext_length=2",
    )
    .unwrap();
    let model = Model::new(&cfg, &init(17), &dev).unwrap();
    let different_weights = Model::new(&cfg, &init(18), &dev).unwrap();
    let key = CacheKey {
        model_digest: "checkpoint-a".into(),
        tokenizer_digest: "tokenizer-a".into(),
        loop_count: None,
    };
    let mut cache = KvCache::new_keyed(&cfg, 1, key.clone(), DType::F64, &dev).unwrap();
    let advance = |model: &Model, cache: &mut KvCache, id, pos| {
        let mask = Tensor::<2, Bool>::ones([1, cache.cache_len() + 1], &dev);
        model.forward_step(
            token_tensor(&dev, &[id], [1, 1]),
            token_tensor(&dev, &[pos], [1, 1]),
            mask,
            cache,
            None,
        )
    };
    cache.check_key(&key).unwrap();
    let incompatible_tokenizer = CacheKey {
        tokenizer_digest: "tokenizer-b".into(),
        ..key.clone()
    };
    let incompatible_checkpoint = CacheKey {
        model_digest: "checkpoint-b".into(),
        ..key
    };
    assert_eq!(
        cache.check_key(&incompatible_tokenizer),
        Err(KvCacheError::Mismatch)
    );
    assert_eq!(
        cache.check_key(&incompatible_checkpoint),
        Err(KvCacheError::Mismatch)
    );
    advance(&model, &mut cache, 4, 12).unwrap();
    assert!(matches!(
        advance(&different_weights, &mut cache, 7, 13),
        Err(ModelError::Cache(KvCacheError::Mismatch))
    ));
    let cached = advance(&model, &mut cache, 7, 13).unwrap();
    let full = model
        .forward(ForwardInput {
            token_ids: token_tensor(&dev, &[4, 7], [1, 2]),
            position_ids: token_tensor(&dev, &[12, 13], [1, 2]),
            attention_mask: Tensor::ones([1, 1, 2, 2], &dev),
            loop_count: None,
        })
        .unwrap()
        .logits
        .narrow(1, 1, 1);
    parity(&read_floats(cached), &read_floats(full));
    let (phase, k, v) = cache
        .layer(LogicalLayer {
            physical_block: 0,
            iteration: 0,
        })
        .unwrap();
    assert_eq!(phase, LayerPhase::Dense);
    assert_eq!((k.dtype(), v.dtype()), (DType::F64, DType::F64));
    assert_eq!(cache.bytes(), 2 * 2 * 2 * 12 * 2 * 8);
    assert!(matches!(
        advance(&model, &mut cache, 8, 14),
        Err(ModelError::Cache(KvCacheError::ContextLimit))
    ));
    assert_eq!(cache.cache_len(), 2);
}

#[test]
fn seed_replays_bit_identical_parameters() {
    let dev = Device::flex();
    let cfg = loop_config(true);
    let a = Weights::new(&Model::new(&cfg, &init(859), &dev).unwrap());
    let b = Weights::new(&Model::new(&cfg, &init(859), &dev).unwrap());
    assert_eq!(a.0, b.0);
    let c = Weights::new(&Model::new(&cfg, &init(860), &dev).unwrap());
    assert_ne!(a.0["token_embd"], c.0["token_embd"]);
    assert_eq!(a.0["loop_injection_alpha"], [f64::from(0.13f32)]);
    assert_eq!(a.0["blocks.0.attn_q_norm"], [1.0; 12]);
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 24, rng_algorithm: RngAlgorithm::ChaCha, rng_seed: RngSeed::Fixed(921),
        failure_persistence: None, ..ProptestConfig::default()
    })]

    #[test]
    fn rope_depends_only_on_relative_position(
        x in prop::collection::vec(-1.0..1.0f64, 12),
        y in prop::collection::vec(-1.0..1.0f64, 12),
        start in 0..96i32,
        delta in 0..24i32,
        split in any::<bool>(),
    ) {
        let dev = Device::flex();
        let x = floats(&dev, &x, [1,1,1,12]);
        let y = floats(&dev, &y, [1,1,1,12]);
        let layout = if split { RopeLayout::SplitHalf } else { RopeLayout::Adjacent };
        let rotate = |x, pos| rope(x, &RopeAngles::new(token_tensor(&dev,&[pos],[1,1]),12,10_000.0), layout);
        let dot = |a: Tensor<4>, b: Tensor<4>| (a*b).sum().into_scalar::<f32>();
        assert_relative_eq!(
            dot(rotate(x.clone(),start), rotate(y.clone(),start+delta)),
            dot(x, rotate(y,delta)),
            epsilon = 1e-5, max_relative = 1e-4
        );
    }

    #[test]
    fn a_future_token_cannot_change_prior_logits(
        ids in prop::collection::vec(0..512i32, 6),
        future in 1..6usize,
        loops in prop::option::of(1..=3u32),
        seed in any::<u64>(),
    ) {
        let dev = Device::flex();
        let cfg = if loops.is_some() { loop_config(true) } else { micro() };
        let model = Model::new(&cfg,&init(seed),&dev).unwrap();
        let evaluate = |tokens: &[i32]| read_floats(model.forward(ForwardInput {
            token_ids: token_tensor(&dev,tokens,[1,6]),
            position_ids: token_tensor(&dev,&[0,1,2,3,4,5],[1,6]),
            attention_mask: mask_tensor(&dev,&[true;36],[1,1,6,6]),
            loop_count: loops,
        }).unwrap().logits.narrow(1,0,future));
        let before = evaluate(&ids);
        let mut changed = ids;
        changed[future] = (changed[future] + 1) % 512;
        parity(&evaluate(&changed), &before);
    }
}
