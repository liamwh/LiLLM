use lillm_core::config::ModelConfig;
use lillm_core::model::InitConfig;
use uuid::Uuid;

use super::*;
use crate::checkpoint::{self, CheckpointKind, Lineage, Metadata, Stage};
use crate::config::{DataIdentity, Precision, Sha256Digest};

// The unscaled source table in arXiv:2505.16932v2, Algorithm 1. The oracle
// explicitly rescales the input of each polynomial rather than its coefficients.
const SOURCE: [(f64, f64, f64); 8] = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
];

fn express_reference(input: &[f64], rows: usize, cols: usize, cfg: Muon) -> Vec<f64> {
    let divisor = 1.01
        * input
            .iter()
            .fold(0.0_f64, |norm, &v| norm.hypot(v))
            .max(cfg.epsilon);
    let mut x: Vec<_> = input.iter().map(|v| v / divisor).collect();
    for (i, &(a, b, c)) in SOURCE.iter().take(usize::from(cfg.iterations)).enumerate() {
        if i < 7 {
            for v in &mut x {
                *v /= 1.01;
            }
        }
        // Always multiply on the right, independently of training orientation.
        let gram: Vec<f64> = (0..cols * cols)
            .map(|ij| {
                (0..rows)
                    .map(|k| x[k * cols + ij / cols] * x[k * cols + ij % cols])
                    .sum()
            })
            .collect();
        let mul_gram = |u: &[f64]| -> Vec<f64> {
            (0..rows * cols)
                .map(|ij| {
                    (0..cols)
                        .map(|k| u[ij / cols * cols + k] * gram[k * cols + ij % cols])
                        .sum()
                })
                .collect()
        };
        let cubed = mul_gram(&x);
        let fifth = mul_gram(&cubed);
        for (j, v) in x.iter_mut().enumerate() {
            *v = a * *v + b * cubed[j] + c * fifth[j];
        }
    }
    x
}

#[test]
fn polar_express_coefficients_pin_the_primary_source_safety_schedule() {
    let actual = muon::coefficients(Orthogonalization::PolarExpressV1);
    assert_eq!(
        actual.len(),
        SOURCE.len(),
        "the pinned table must contain all eight source polynomials"
    );
    for (i, (&(a, b, c), &(source_a, source_b, source_c))) in actual.iter().zip(&SOURCE).enumerate()
    {
        let safety: f64 = if i == 7 { 1.0 } else { 1.01 };
        assert_relative_eq!(a, source_a / safety, max_relative = 2e-15);
        assert_relative_eq!(b, source_b / safety.powi(3), max_relative = 2e-15);
        assert_relative_eq!(c, source_c / safety.powi(5), max_relative = 2e-15);
    }
}

#[test]
fn polar_express_matches_every_source_prefix_and_orthogonalises_the_nonzero_spectrum() {
    let cfg = Muon::qwen_style(Muon::default().rate);
    for (shape, input) in [
        ([2, 2], vec![0.75, -0.5, 0.0625, 0.125]),
        ([2, 3], vec![1.0, -0.5, 0.125, 0.25, -0.75, 0.0625]),
        ([3, 2], vec![1.0, 0.25, -0.5, -0.75, 0.125, 0.0625]),
        ([3, 2], vec![1.0, 2.0, -0.5, -1.0, 0.25, 0.5]),
        ([2, 2], vec![1e-21, 0.0, -1e-22, 5e-21]),
        ([2, 2], vec![2e30, 0.0, 1e30, -2e30]),
        ([2, 2], vec![0.0; 4]),
    ] {
        for iterations in 1..=8 {
            let cfg = Muon { iterations, ..cfg };
            let got = muon::orthogonalize(tensor(&input).reshape(shape), cfg);
            let got = read(got.reshape([input.len()]));
            close(
                &got,
                &express_reference(&input, shape[0], shape[1], cfg),
                6e-5,
            );
            if input.iter().all(|&x| x == 0.0) {
                assert_eq!(got, input, "polar iterations must preserve exact zero");
            }
        }
    }
    // These known singular values include an exact zero and a small nonzero.
    let input = tensor(&[2.0, 0.0, 0.0, 0.0, -0.025, 0.0, 0.0, 0.0, 0.0]).reshape([3, 3]);
    let got = read(muon::orthogonalize(input, cfg).reshape([9]));
    close(&got, &[1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0], 4e-5);
}

#[test]
fn muon_recipe_preserves_legacy_bytes_and_checks_iteration_bounds() {
    let default = Muon::default();
    let old = r#"{"rate":{"peak_lr":0.02,"peak_decay":0.0},"momentum":0.95,"nesterov":true,"epsilon":1e-7,"iterations":5,"orthogonalization":"quintic_v1","scaling":"standard"}"#;
    assert_eq!(
        serde_json::from_str::<Muon>(old).unwrap(),
        default,
        "old recipes must select unchanged arithmetic"
    );
    assert_eq!(
        serde_json::to_string(&default).unwrap(),
        old,
        "legacy recipe hashing must not change"
    );
    let cfg: Muon =
        serde_json::from_str(&old.replace("quintic_v1", "newton_schulz_fixed")).unwrap();
    let weight = tensor(&[0.125, -0.25, 0.75, 0.0625]).reshape([2, 2]);
    assert_eq!(
        read(muon::orthogonalize(weight.clone(), cfg).reshape([4])),
        read(muon::orthogonalize(weight, default).reshape([4])),
        "explicit fixed v1 must be bitwise compatible with the legacy polynomial"
    );
    for (name, cap) in [
        ("quintic_v1", 16),
        ("newton_schulz_fixed", 16),
        ("polar_express", 8),
    ] {
        let cfg: Muon = serde_json::from_str(&old.replace("quintic_v1", name)).unwrap();
        for iterations in [0, 3, 5, 8, cap, cap + 1] {
            assert_eq!(
                Muon { iterations, ..cfg }.validate().is_ok(),
                (1..=cap).contains(&iterations),
                "wrong iteration bounds for {name}"
            );
        }
    }
    let configured: Muon = serde_json::from_str(&old.replace(
        "\"scaling\":\"standard\"",
        "\"scaling\":\"standard\",\"split\":\"head\"",
    ))
    .unwrap();
    assert_eq!(
        configured.split,
        MuonSplit::Head,
        "head mode must be selectable in a persisted recipe"
    );
}

const COLS: usize = 8;
// Projection rows and true head width; the KV projections store two heads each,
// whereas Q stores four. SwiGLU gate and up are not eligible for head splits.
const PROJECTIONS: [(&str, usize, Option<usize>); 5] = [
    ("blocks.0.attn_q", 8, Some(2)),
    ("blocks.0.attn_k", 4, Some(2)),
    ("blocks.0.attn_v", 4, Some(2)),
    ("blocks.0.ffn_gate", 12, None),
    ("blocks.0.ffn_up", 12, None),
];
const ARCH: &str = r#"
schema_version=1
family="dense"
[shape]
vocab_size=263
d_model=8
n_layers=1
n_q_heads=4
n_kv_heads=2
d_head=2
context_length=4
[shape.mlp]
hidden=12
activation="swiglu"
"#;

#[derive(Module, Debug)]
struct FusedProjections {
    qkv: Param<Tensor<2>>,
    gate_up: Param<Tensor<2>>,
}

impl FusedProjections {
    fn from_flat(values: &[f64]) -> Self {
        let split = 16 * COLS;
        Self {
            qkv: Param::from_tensor(tensor(&values[..split]).reshape([16, COLS]).autodiff()),
            gate_up: Param::from_tensor(tensor(&values[split..]).reshape([24, COLS]).autodiff()),
        }
        .train()
    }

    fn flat(&self) -> Tensor<1> {
        Tensor::cat(
            vec![
                self.qkv.val().reshape([16 * COLS]),
                self.gate_up.val().reshape([24 * COLS]),
            ],
            0,
        )
    }
}

fn assign(name: &str, group: Group) -> Assignment {
    Assignment {
        name: name.into(),
        aliases: vec![],
        group,
    }
}

fn fused_layout(split: MuonSplit) -> Vec<MuonParent> {
    let mut layout = Vec::new();
    for (parameter, declared) in [("qkv", &PROJECTIONS[..3]), ("gate_up", &PROJECTIONS[3..])] {
        let mut row_end = 0;
        let mut slices = Vec::new();
        for &(name, rows, heads) in declared {
            let head_width = heads.filter(|_| split == MuonSplit::Head);
            let width = head_width.unwrap_or(rows);
            for i in 0..rows / width {
                let logical_id = if head_width.is_some() {
                    format!("{name}.head.{i}")
                } else {
                    name.into()
                };
                slices.push(MuonSlice {
                    logical_id,
                    row_start: row_end,
                    row_end: row_end + width,
                });
                row_end += width;
            }
        }
        layout.push(MuonParent {
            parameter: parameter.into(),
            shape: [row_end, COLS],
            slices,
        });
    }
    layout
}

fn parameter_values(model: &Model, params: &[ParamId]) -> Vec<f64> {
    struct Inventory<'a>(&'a [ParamId], Vec<Option<Tensor<1>>>);
    impl ModuleVisitor for Inventory<'_> {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if let Some(i) = self.0.iter().position(|&id| parameter.id == id) {
                let value = parameter.val();
                let len: usize = value.dims().iter().product();
                self.1[i] = Some(value.reshape([len]));
            }
        }
    }
    let mut visitor = Inventory(params, vec![None; params.len()]);
    model.visit(&mut visitor);
    read(Tensor::cat(
        visitor.1.into_iter().map(Option::unwrap).collect(),
        0,
    ))
}

#[test]
fn unequal_gqa_and_swiglu_match_fused_updates_and_restore_parent_momentum() {
    let device = Device::flex().autodiff();
    let arch = ModelConfig::from_toml_str(ARCH).unwrap();
    let mut final_weights = Vec::new();
    for split in [MuonSplit::Projection, MuonSplit::Head] {
        let cfg = Muon {
            split,
            ..Muon::qwen_style(Rate {
                peak_lr: 0.025,
                peak_decay: 0.0625,
            })
        };
        let config = OptimizerConfig {
            matrix: MatrixOptimizer::Muon(cfg),
            ..OptimizerConfig::default()
        };
        let mut dense = Model::new(&arch, &InitConfig::default(), &device)
            .unwrap()
            .train();
        let mut dense_optim = GroupedOptimizer::for_model(&dense, config).unwrap();
        let ids = PROJECTIONS.map(|(name, _, _)| {
            let member = dense_optim
                .membership()
                .iter()
                .find(|p| p.assignment.name == name)
                .unwrap();
            ParamId::from(member.id)
        });
        let mut expected = parameter_values(&dense, &ids);
        let mut momentum = vec![0.0; expected.len()];
        let mut fused = FusedProjections::from_flat(&expected);
        let assignments = [
            assign("qkv", Group::Matrix),
            assign("gate_up", Group::Matrix),
        ];
        let mut fused_optim = GroupedOptimizer::new_with_muon_layout(
            &fused,
            config,
            assignments.clone(),
            fused_layout(split),
        )
        .unwrap();
        for (name, rows, head_width) in PROJECTIONS {
            let owner = dense_optim
                .muon_layout()
                .iter()
                .find(|p| p.parameter == name)
                .unwrap();
            let width = head_width
                .filter(|_| split == MuonSplit::Head)
                .unwrap_or(rows);
            let got: Vec<_> = owner
                .slices
                .iter()
                .map(|s| (s.row_start, s.row_end))
                .collect();
            let expected: Vec<_> = (0..rows)
                .step_by(width)
                .map(|start| (start, start + width))
                .collect();
            assert_eq!(got, expected, "wrong logical output rows for {name}");
        }
        for (i, multiplier) in [1.0, 0.0, 0.5].into_iter().enumerate() {
            let grad: Vec<_> = (0..expected.len())
                .map(|j| ((j * j + j * (17 + i) + 13 * i) % 101) as f64 / 64.0 - 0.5)
                .collect();
            let mut dense_grad = GradientsParams::new();
            let mut start = 0;
            for (id, (_, rows, _)) in ids.into_iter().zip(PROJECTIONS) {
                let end = start + rows * COLS;
                dense_grad.register(
                    id,
                    tensor(&grad[start..end])
                        .reshape([rows, COLS])
                        .cast(DType::BF16),
                );
                start = end;
            }
            let mut fused_grad = GradientsParams::new();
            fused_grad.register(
                fused.qkv.id,
                tensor(&grad[..16 * COLS])
                    .reshape([16, COLS])
                    .cast(DType::BF16),
            );
            fused_grad.register(
                fused.gate_up.id,
                tensor(&grad[16 * COLS..])
                    .reshape([24, COLS])
                    .cast(DType::BF16),
            );
            (dense, _) = dense_optim
                .step(&dense, dense_grad, 1, 100.0, multiplier)
                .unwrap();
            let (next_fused, stats) = fused_optim
                .step(&fused, fused_grad, 1, 100.0, multiplier)
                .unwrap();
            fused = next_fused;
            assert_eq!(
                stats.group_rates[&Group::Matrix].updated_parameters,
                2,
                "count fused owners, not the logical operations"
            );
            assert!(
                stats.muon_orthogonalization > Duration::ZERO,
                "CPU Muon updates must report orthogonalisation time"
            );
            assert_eq!(
                fused_optim.state_len(),
                2,
                "only the two physical parents own FP32 state"
            );
            let nesterov: Vec<_> = momentum
                .iter_mut()
                .zip(grad)
                .map(|(m, g)| {
                    *m = cfg.momentum * *m + g;
                    g + cfg.momentum * *m
                })
                .collect();
            for (id, expected_m) in [
                (fused.qkv.id, &momentum[..16 * COLS]),
                (fused.gate_up.id, &momentum[16 * COLS..]),
            ] {
                let state = &fused_optim.slots[&id];
                assert_eq!(
                    state.step.get(),
                    (i + 1) as u64,
                    "one step per parent even at zero LR"
                );
                assert_eq!(
                    state.first.dtype(),
                    DType::F32,
                    "BF16 gradients must be promoted before momentum"
                );
                assert!(
                    state.second.is_none(),
                    "Muon must not allocate an AdamW second moment"
                );
                close(&read(state.first.clone()), expected_m, 1e-6);
            }
            let mut offset = 0;
            for (_, rows, heads) in PROJECTIONS {
                let width = heads.filter(|_| split == MuonSplit::Head).unwrap_or(rows);
                let scale = (0.04 * width.max(COLS) as f64).sqrt();
                for _ in 0..rows / width {
                    let end = offset + width * COLS;
                    let dir = express_reference(&nesterov[offset..end], width, COLS, cfg);
                    for (weight, dir) in expected[offset..end].iter_mut().zip(dir) {
                        *weight -= cfg.rate.peak_decay * multiplier * *weight
                            + cfg.rate.peak_lr * multiplier * scale * dir;
                    }
                    offset = end;
                }
            }
            let actual = read(fused.flat());
            close(&actual, &expected, 6e-5);
            close(&parameter_values(&dense, &ids), &actual, 1e-6);
            if i == 1 {
                let root = tempfile::tempdir().unwrap();
                let metadata = checkpoint_metadata(arch.clone(), 2);
                let published =
                    checkpoint::publish(root.path(), metadata, &fused, &fused_optim, &()).unwrap();
                let fresh = FusedProjections::from_flat(&[0.0; 40 * COLS]);
                let (restored, optimizer, (), mut manifest) =
                    checkpoint::load_native(&published.path, fresh, &device, assignments.clone())
                        .unwrap();
                assert_eq!(
                    read(restored.flat()),
                    actual,
                    "native weight restore changed a bit"
                );
                for (id, before) in &fused_optim.slots {
                    let after = &optimizer.slots[id];
                    assert_eq!(
                        read(after.first.clone()),
                        read(before.first.clone()),
                        "FP32 momentum restore changed a bit"
                    );
                    assert_eq!(
                        after.step, before.step,
                        "the parent counter must restore exactly"
                    );
                }
                let slices = &mut manifest.muon_layout[0].slices;
                let a = slices[0].logical_id.clone();
                slices[0].logical_id = slices[1].logical_id.clone();
                slices[1].logical_id = a;
                assert!(
                    checkpoint::restore_optimizer(
                        &published.path,
                        &device,
                        &mut fused_optim,
                        &manifest,
                    )
                    .is_err(),
                    "resume accepted a different logical mapping for the same parents"
                );
                (fused, fused_optim) = (restored, optimizer);
            }
        }
        final_weights.push(expected);
    }
    assert!(
        final_weights[0]
            .iter()
            .zip(&final_weights[1])
            .any(|(projection, head)| (projection - head).abs() > 0.001),
        "the fixture must distinguish projection from head updates"
    );
}

fn checkpoint_metadata(model: ModelConfig, step: u64) -> Metadata {
    let digest = Sha256Digest::of(b"semantic Muon fixture");
    Metadata {
        stage: Stage::Pretrain,
        kind: CheckpointKind::Periodic,
        lineage: Lineage {
            run_id: Uuid::now_v7(),
            job_id: Uuid::now_v7(),
            attempt: 1,
            parent: None,
        },
        model,
        recipe_digest: digest,
        data: DataIdentity {
            dataset: digest,
            tokenizer: digest,
        },
        precision: Precision::F32,
        step: OptimizerStep::new(step),
    }
}

#[test]
fn fused_layout_rejects_non_partitions_and_non_muon_owners() {
    let fused = FusedProjections::from_flat(&[0.0; 40 * COLS]);
    let cfg = OptimizerConfig {
        matrix: MatrixOptimizer::Muon(Muon::default()),
        ..OptimizerConfig::default()
    };
    let baseline = fused_layout(MuonSplit::Projection);
    assert!(
        GroupedOptimizer::new_with_muon_layout(
            &fused,
            cfg,
            [
                assign("qkv", Group::Matrix),
                assign("gate_up", Group::Matrix)
            ],
            baseline.clone(),
        )
        .is_ok(),
        "valid output rows must remain usable"
    );
    let head_only = OptimizerConfig {
        matrix: MatrixOptimizer::Muon(Muon {
            split: MuonSplit::Head,
            ..Muon::default()
        }),
        ..cfg
    };
    assert!(
        GroupedOptimizer::new(
            &fused,
            head_only,
            [
                assign("qkv", Group::Matrix),
                assign("gate_up", Group::Matrix)
            ]
        )
        .is_err(),
        "head mode cannot infer Q/K/V rows from a custom module's physical shapes"
    );
    for change in 0..6 {
        let mut layout = baseline.clone();
        let mut qkv_group = Group::Matrix;
        match change {
            0 => layout[0].slices[1].row_start -= 1,
            1 => layout[0].slices[1].row_start += 1,
            2 => layout[0].slices[2].row_end -= 1,
            3 => layout[0].slices[1].logical_id = layout[0].slices[0].logical_id.clone(),
            4 => qkv_group = Group::Adapter,
            5 => {
                layout.pop();
            }
            _ => unreachable!(),
        }
        assert!(
            GroupedOptimizer::new_with_muon_layout(
                &fused,
                cfg,
                [assign("qkv", qkv_group), assign("gate_up", Group::Matrix)],
                layout,
            )
            .is_err(),
            "ambiguous or incompatible layout {change} must fail before updating"
        );
    }
}

#[test]
fn legacy_checkpoint_without_logical_layout_restores_projection_momentum() {
    let device = Device::flex().autodiff();
    let arch = ModelConfig::from_toml_str(ARCH).unwrap();
    let model = Model::new(&arch, &InitConfig::default(), &device)
        .unwrap()
        .train();
    let cfg = OptimizerConfig {
        matrix: MatrixOptimizer::Muon(Muon::default()),
        ..OptimizerConfig::default()
    };
    let mut optimizer = GroupedOptimizer::for_model(&model, cfg).unwrap();
    let q = optimizer
        .membership()
        .iter()
        .find(|p| p.assignment.name == "blocks.0.attn_q")
        .unwrap();
    let id = ParamId::from(q.id);
    let mut gradient = GradientsParams::new();
    gradient.register(id, tensor(&[0.0625; 64]).reshape([8, 8]));
    let (model, _) = optimizer.step(&model, gradient, 1, 100.0, 1.0).unwrap();
    let root = tempfile::tempdir().unwrap();
    let metadata = checkpoint_metadata(arch, 1);
    let published = checkpoint::publish(root.path(), metadata, &model, &optimizer, &()).unwrap();

    // Rewrite the fixture as a pre-A32 manifest, including its content-addressed name.
    let mut wire = serde_json::to_value(&published.manifest).unwrap();
    wire.as_object_mut().unwrap().remove("muon_layout");
    let bytes = serde_json::to_vec_pretty(&wire).unwrap();
    std::fs::write(published.path.join("manifest.json"), &bytes).unwrap();
    let old = root.path().join(Sha256Digest::of(&bytes).to_string());
    std::fs::rename(published.path, &old).unwrap();

    let manifest = checkpoint::verify(&old).unwrap();
    let mut resumed = GroupedOptimizer::for_model(&model, cfg).unwrap();
    checkpoint::restore_optimizer(&old, &device, &mut resumed, &manifest).unwrap();
    let before = &optimizer.slots[&id];
    let after = &resumed.slots[&id];
    assert_eq!(
        read(before.first.clone()),
        read(after.first.clone()),
        "the legacy record still owns the same physical momentum"
    );
    assert_eq!(before.step, after.step, "the legacy counter changed");
}

#[test]
fn muon_leaves_residual_gates_tables_adapters_and_frozen_parameters_outside_its_plan() {
    let splits = Muon {
        split: MuonSplit::Head,
        ..Muon::default()
    };
    let cfg = OptimizerConfig {
        matrix: MatrixOptimizer::Muon(splits),
        embedding: AdamW {
            rate: Rate {
                peak_lr: 0.01,
                peak_decay: 0.125,
            },
            ..AdamW::default()
        },
        ..OptimizerConfig::default()
    };
    let base = ModelConfig::from_toml_str(ARCH).unwrap();
    let device = Device::flex().autodiff();
    for wide in [false, true] {
        let mut wire = serde_json::to_value(&base).unwrap();
        wire["gate_rank"] = 2.into();
        let gates: &[_] = if wide {
            wire["residual"] = "gated_branches".into();
            wire["branches"] = 2.into();
            &[
                "blocks.0.attn_residual_gate.read.down",
                "blocks.0.attn_residual_gate.read.up",
                "blocks.0.attn_residual_gate.write",
            ]
        } else {
            wire["pre_norm"] = "gated".into();
            &["blocks.0.attn_norm_gate.down", "blocks.0.attn_norm_gate.up"]
        };
        wire["ngram_memory"] = "hashed".into();
        wire["ngram"] = serde_json::json!({"orders": [2], "buckets": [7], "width": 4});
        let arch = ModelConfig::from_json_value(wire).unwrap();
        let model = Model::new(&arch, &InitConfig::default(), &device)
            .unwrap()
            .train();
        let mut optimizer = GroupedOptimizer::for_model(&model, cfg).unwrap();
        let member = |name| {
            optimizer
                .membership()
                .iter()
                .find(|p| p.assignment.name == name)
                .unwrap()
        };
        for &gate in gates {
            assert_eq!(
                member(gate).assignment.group,
                Group::Scale,
                "residual gating matrix {gate} must use AdamW"
            );
        }
        assert_eq!(
            member("ngram.projection").assignment.group,
            Group::Matrix,
            "ngram projection must use the ordinary matrix policy"
        );
        assert_eq!(
            member("token_embd").assignment.aliases,
            ["output"],
            "the tied output must not own a duplicate update"
        );
        assert!(
            optimizer.muon_layout().iter().any(|parent| {
                parent.parameter == "blocks.0.attn_output" && parent.is_whole_projection()
            }),
            "head mode must not split attention output"
        );
        let table = member("ngram.bigram");
        let id = ParamId::from(table.id);
        let before = parameter_values(&model, &[id]);
        let mut gradient = GradientsParams::new();
        gradient.register(id, tensor(&[0.0; 32]).reshape([8, 4]));
        let (updated, stats) = optimizer.step(&model, gradient, 1, 100.0, 1.0).unwrap();
        assert_eq!(
            parameter_values(&updated, &[id]),
            before,
            "ngram tables must not inherit embedding decay"
        );
        assert_eq!(
            stats.group_rates[&Group::NgramTable].delta,
            0.0,
            "published shrinkage must match the no-decay table policy"
        );
    }
    let mut fixture = FusedProjections::from_flat(&[0.125; 40 * COLS]);
    fixture.qkv = fixture.qkv.map(|value| value.set_require_grad(false));
    let mut optimizer = GroupedOptimizer::new(
        &fixture,
        cfg,
        [
            assign("qkv", Group::Frozen),
            assign("gate_up", Group::Adapter),
        ],
    )
    .unwrap();
    let before = read(fixture.qkv.val().reshape([16 * COLS]));
    let mut gradient = GradientsParams::new();
    gradient.register(
        fixture.gate_up.id,
        tensor(&[0.25; 24 * COLS]).reshape([24, COLS]),
    );
    let (updated, stats) = optimizer.step(&fixture, gradient, 1, 100.0, 1.0).unwrap();
    assert_eq!(
        read(updated.qkv.val().reshape([16 * COLS])),
        before,
        "a frozen rank-two parameter must not move"
    );
    assert_eq!(
        optimizer.state_len(),
        1,
        "only the adapter owns optimiser state"
    );
    assert!(
        optimizer.slots[&fixture.gate_up.id].second.is_some(),
        "a rank-two LoRA adapter must use AdamW, not Muon"
    );
    assert_eq!(
        stats.muon_orthogonalization,
        Duration::ZERO,
        "adapter-only updates must not report Muon work"
    );
}
