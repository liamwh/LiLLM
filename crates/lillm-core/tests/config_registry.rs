//! Configuration schema and independent layout counts.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashSet;

use burn::prelude::Device;
use lillm_core::{
    config::{Activation, ConfigError, Family, ModelConfig, PreNorm, RopeLayout, TrainingLoops},
    model::{InitConfig, Model},
    registry::{
        OptimGroup, ParamKind, count_unique_parameters, flops_estimate, logical_depth,
        parameter_layout,
    },
};
use proptest::prelude::*;
use proptest::test_runner::{RngAlgorithm, RngSeed};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde_json::{Value, json};

const LOOP: &str = r#"schema_version = 1
family = "loop"
profile = "base"
[loop]
prelude_layers = 1
core_layers = 2
coda_layers = 1
max_inference_loops = 8
injection = "none"
train_loops = 3
"#;
const QWEN: &str = "schema_version = 1\nfamily = \"qwen-compatible\"\nprofile = \"micro\"";

#[test]
fn gated_norm_resolution_preserves_legacy_rms_identity_and_rejects_strict_qwen() {
    let dense = "schema_version = 1\nfamily = \"dense\"\nprofile = \"micro\"\n";
    let legacy = ModelConfig::from_toml_str(dense).unwrap();
    let rms = ModelConfig::from_toml_str(&format!("{dense}pre_norm = \"rms\"")).unwrap();
    assert_eq!(legacy.pre_norm(), PreNorm::Rms);
    assert_eq!(legacy.digest(), rms.digest());
    let wire = serde_json::to_value(&legacy).unwrap();
    assert!(wire.get("pre_norm").is_none() && wire.get("gate_rank").is_none());
    let gated = ModelConfig::from_toml_str(&format!("{dense}pre_norm = \"gated\"")).unwrap();
    assert_eq!(gated.pre_norm(), PreNorm::Gated);
    assert_eq!(gated.gate_rank(), Some(6));
    assert_eq!(
        gated,
        ModelConfig::from_toml_str(&gated.to_toml_string().unwrap()).unwrap()
    );
    assert_eq!(
        gated.digest(),
        ModelConfig::from_toml_str(&format!("{dense}pre_norm = \"gated\"\ngate_rank = 6"))
            .unwrap()
            .digest(),
    );
    assert_ne!(gated.digest(), rms.digest());
    assert_ne!(
        gated.digest(),
        ModelConfig::from_toml_str(&format!("{dense}pre_norm = \"gated\"\ngate_rank = 5"))
            .unwrap()
            .digest(),
    );
    for (text, expected) in [
        (
            format!("{dense}pre_norm = \"gated\"\ngate_rank = 0"),
            "gate_rank",
        ),
        (
            format!("{dense}pre_norm = \"rms\"\ngate_rank = 3"),
            "gate_rank",
        ),
        (format!("{QWEN}\npre_norm = \"gated\""), "pre_norm"),
    ] {
        assert!(matches!(
            ModelConfig::from_toml_str(&text),
            Err(ConfigError::Invalid { path, .. }) if path == expected
        ));
    }
}

#[test]
fn gated_norm_layout_counts_physical_weights_and_logical_flops() {
    let dev = Device::flex();
    for baseline in [
        ModelConfig::profile_preset("micro").unwrap(),
        ModelConfig::from_toml_str(&LOOP.replace("base", "micro")).unwrap(),
    ] {
        let mut wire = serde_json::to_value(&baseline).unwrap();
        wire["pre_norm"] = json!("gated");
        wire["gate_rank"] = json!(3);
        let cfg = ModelConfig::from_json_value(wire).unwrap();
        let d = cfg.shape().d_model;
        let layout = parameter_layout(&cfg).unwrap();
        let live = Model::new(&cfg, &InitConfig::default(), &dev)
            .unwrap()
            .parameter_paths();
        let gates: Vec<_> = layout
            .iter()
            .filter(|p| p.kind == ParamKind::NormGateMatrix)
            .collect();
        assert_eq!(gates.len(), 4 * cfg.shape().n_layers as usize);
        for (spec, param) in layout.iter().zip(&live) {
            assert_eq!(spec.name, param.path);
            assert_eq!(spec.shape, param.shape);
        }
        assert_eq!(layout.len(), live.len());
        assert_eq!(
            live.iter().map(|p| p.id).collect::<HashSet<_>>().len(),
            live.len()
        );
        for gate in gates {
            assert_eq!(gate.optimizer_group, OptimGroup::AdamW);
            assert_eq!(
                gate.shape,
                if gate.name.ends_with(".down") {
                    [3, d]
                } else {
                    [d, 3]
                }
            );
        }
        assert_eq!(
            count_unique_parameters(&cfg).unwrap().get()
                - count_unique_parameters(&baseline).unwrap().get(),
            4 * d as u64 * 3 * u64::from(cfg.shape().n_layers),
        );
        assert_eq!(
            flops_estimate(&cfg, 1).matmul - flops_estimate(&baseline, 1).matmul,
            6.0 * 4.0 * d as f64 * 3.0 * f64::from(logical_depth(&cfg)),
        );
    }
}

#[test]
fn materialised_profiles_and_exact_counts() {
    for (name, count, materialised) in [
        ("micro", 63_264, include_str!("../../../configs/micro.toml")),
        (
            "tiny",
            1_246_592,
            include_str!("../../../configs/tiny.toml"),
        ),
        (
            "small",
            3_934_976,
            include_str!("../../../configs/small.toml"),
        ),
        (
            "medium",
            7_766_560,
            include_str!("../../../configs/medium.toml"),
        ),
        (
            "base",
            14_163_328,
            include_str!("../../../configs/base.toml"),
        ),
    ] {
        let cfg = ModelConfig::from_toml_str(&format!(
            "schema_version = 1\nfamily = \"dense\"\nprofile = \"{name}\""
        ))
        .unwrap();
        assert_eq!(cfg, ModelConfig::profile_preset(name).unwrap());
        assert_eq!(
            cfg,
            ModelConfig::from_toml_str(materialised).unwrap(),
            "committed profile {name} must match its preset"
        );
        let text = cfg.to_toml_string().unwrap();
        assert!(!text.contains("profile"));
        assert!(
            text.contains("[shape.attention]")
                && text.contains("[norm]")
                && text.contains("[embeddings]")
        );
        assert_eq!(cfg, ModelConfig::from_toml_str(&text).unwrap());
        let layout = parameter_layout(&cfg).unwrap();
        assert_eq!(layout.iter().map(|p| p.count.get()).sum::<u64>(), count);
        assert_eq!(count_unique_parameters(&cfg).unwrap().get(), count);
        assert_eq!(layout[0].aliases, ["output"]);
    }
    assert!(ModelConfig::profile_preset("hybrid").is_none());
}

#[test]
fn loop_and_qwen_round_trip_and_digest() {
    let variable = LOOP.replace(
        "train_loops = 3",
        "[loop.variable_loops]\nmin = 1\nmax = 3\ndistribution = \"uniform\"",
    );
    let fixed = ModelConfig::from_toml_str(LOOP).unwrap();
    let cfg = ModelConfig::from_toml_str(&variable).unwrap();
    assert_eq!(fixed.shape().n_layers, 4);
    assert_eq!(count_unique_parameters(&fixed).unwrap().get(), 7_868_288);
    assert_eq!(logical_depth(&cfg), 8);
    assert!(matches!(
        cfg.recurrence().unwrap().training_loops(),
        TrainingLoops::Variable { .. }
    ));
    let variable = cfg.recurrence().unwrap();
    let mut rng = ChaCha20Rng::seed_from_u64(7);
    for _ in 0..9 {
        variable.sample_train_loops(&mut rng);
    }
    let mut resumed = rng.clone();
    assert_eq!(fixed.recurrence().unwrap().sample_train_loops(&mut rng), 3);
    let mut depths = HashSet::new();
    for _ in 0..32 {
        let depth = variable.sample_train_loops(&mut rng);
        assert_eq!(depth, variable.sample_train_loops(&mut resumed));
        depths.insert(depth);
    }
    assert_eq!(depths, HashSet::from([1, 2, 3]));
    assert_ne!(cfg.digest(), fixed.digest());
    let compute = flops_estimate(&cfg, 100);
    assert!(compute.matmul > compute.attention && compute.attention > 0.0);
    assert!(compute.assumptions.contains("logical depth 8"));
    let qwen = ModelConfig::from_toml_str(QWEN).unwrap();
    assert_eq!(qwen.family(), Family::QwenCompatible);
    assert_eq!(qwen.norm().epsilon, 1e-6);
    assert_eq!(qwen.shape().attention.rope_base, 1_000_000.0);
    assert_eq!(qwen.shape().attention.rope_layout, RopeLayout::SplitHalf);
    assert_eq!(qwen.shape().mlp.activation, Activation::Swiglu);
    for cfg in [fixed, cfg, qwen] {
        let text = cfg.to_toml_string().unwrap();
        assert_eq!(cfg, ModelConfig::from_toml_str(&text).unwrap());
        let mut value = serde_json::to_value(&cfg).unwrap();
        let map = value.as_object_mut().unwrap();
        let field = map.shift_remove("family").unwrap();
        map.insert("family".into(), field);
        assert_eq!(
            cfg.digest(),
            ModelConfig::from_json_value(value.clone())
                .unwrap()
                .digest()
        );
        assert_eq!(cfg, serde_json::from_value::<ModelConfig>(value).unwrap());
    }
}

#[test]
fn committed_recurrence_profiles_match_only_the_declared_axes() {
    let parse = |text| ModelConfig::from_toml_str(text).unwrap();
    let dense = parse(include_str!("../../../configs/small.toml"));
    let depth = parse(include_str!("../../../configs/small-dense-depth8.toml"));
    let fixed = parse(include_str!("../../../configs/small-loop-fixed.toml"));
    let variable = parse(include_str!("../../../configs/small-loop-variable.toml"));
    let micro = parse(include_str!("../../../configs/micro-loop.toml"));
    for qwen in [
        parse(include_str!("../../../configs/qwen-micro.toml")),
        parse(include_str!("../../../configs/qwen-small.toml")),
    ] {
        assert_eq!(
            qwen.family(),
            Family::QwenCompatible,
            "interop profile family"
        );
    }
    assert_eq!(
        dense.shape(),
        fixed.shape(),
        "same physical block dimensions"
    );
    assert_eq!(
        count_unique_parameters(&dense).unwrap(),
        count_unique_parameters(&fixed).unwrap(),
        "tied core matches four dense blocks by unique weights"
    );
    assert_eq!(
        logical_depth(&depth),
        logical_depth(&fixed),
        "effective depth axis"
    );
    assert_eq!(
        fixed.shape(),
        variable.shape(),
        "injection ablation keeps dimensions"
    );
    assert_eq!(
        logical_depth(&micro),
        8,
        "Micro fixture exercises repeated core blocks"
    );
}

fn replace(mut value: Value, path: &str, replacement: Value) -> Value {
    let (table, key) = path.rsplit_once('.').unwrap_or(("", path));
    let mut obj = &mut value;
    if !table.is_empty() {
        for component in table.split('.') {
            obj = &mut obj[component];
        }
    }
    obj[key] = replacement;
    value
}

#[test]
fn rejects_invalid_values_with_field_paths() {
    let dense = serde_json::to_value(ModelConfig::profile_preset("micro").unwrap()).unwrap();
    let fixed = serde_json::to_value(ModelConfig::from_toml_str(LOOP).unwrap()).unwrap();
    let mut variable = fixed.clone();
    variable["loop"]
        .as_object_mut()
        .unwrap()
        .shift_remove("train_loops");
    variable["loop"]["variable_loops"] = json!({"min":1,"max":3,"distribution":"uniform"});
    let qwen = serde_json::to_value(ModelConfig::from_toml_str(QWEN).unwrap()).unwrap();
    for (value, path, replacement) in [
        (&dense, "schema_version", json!(2)),
        (&dense, "shape.d_model", json!(47)),
        (&dense, "shape.n_q_heads", json!(0)),
        (&dense, "shape.n_kv_heads", json!(0)),
        (&dense, "shape.n_kv_heads", json!(3)),
        (&dense, "shape.d_head", json!(0)),
        (&dense, "shape.d_head", json!(3)),
        (&dense, "shape.vocab_size", json!(257)),
        (&dense, "shape.context_length", json!(0)),
        (&dense, "shape.context_length", json!(65537)),
        (&dense, "shape.attention.rope_base", json!(1.0)),
        (&dense, "norm.epsilon", json!(-1e-5)),
        (&dense, "shape.n_layers", json!(0)),
        (&dense, "shape.mlp.hidden", json!(0)),
        (&qwen, "shape.mlp.hidden", json!(0)),
        (&qwen, "shape.mlp.activation", json!("relu2")),
        (&qwen, "shape.attention.rope_layout", json!("adjacent")),
        (&qwen, "shape.attention.qk_norm", json!(false)),
        (&dense, "loop", fixed["loop"].clone()),
        (&qwen, "loop", fixed["loop"].clone()),
        (&fixed, "loop", Value::Null),
        (&fixed, "shape.n_layers", json!(5)),
        (&fixed, "loop.prelude_layers", json!(0)),
        (&fixed, "loop.core_layers", json!(0)),
        (&fixed, "loop.coda_layers", json!(0)),
        (&fixed, "loop.train_loops", json!(0)),
        (&fixed, "loop.train_loops", json!(9)),
        (&fixed, "loop.max_inference_loops", json!(0)),
        (&fixed, "loop.max_inference_loops", json!(65)),
        (&fixed, "loop.injection_alpha", json!(-0.01)),
        (&fixed, "loop.injection_alpha", json!(10.01)),
        (&fixed, "loop.injection_learned", json!(true)),
        (&variable, "loop.variable_loops.min", json!(0)),
        (&variable, "loop.variable_loops.min", json!(4)),
        (&variable, "loop.variable_loops.max", json!(9)),
    ] {
        assert!(
            matches!(ModelConfig::from_json_value(replace(value.clone(), path, replacement)), Err(ConfigError::Invalid { path: p, .. }) if p == path),
            "{path}"
        );
    }
    for (value, path, extra, error_path) in [
        (
            &fixed,
            "loop.variable_loops",
            variable["loop"]["variable_loops"].clone(),
            "loop",
        ),
        (&fixed, "loop.train_loops", Value::Null, "loop"),
        (
            &replace(fixed.clone(), "loop.injection", json!("reinject")),
            "loop.injection_alpha",
            Value::Null,
            "loop.injection_alpha",
        ),
    ] {
        assert!(
            matches!(ModelConfig::from_json_value(replace(value.clone(), path, extra)), Err(ConfigError::Invalid { path: p, .. }) if p == error_path)
        );
    }
    for (value, path, extra) in [
        (&dense, "family", json!("hybrid")),
        (&dense, "shape.surprise", json!(true)),
        (&dense, "shape.mlp.surprise", json!(true)),
        (&dense, "shape.attention.surprise", json!(true)),
        (&dense, "shape.attention.rope_base", json!("wrong type")),
        (&dense, "norm.surprise", json!(true)),
        (&dense, "embeddings.surprise", json!(true)),
        (&dense, "surprise", json!(true)),
        (&fixed, "loop.surprise", json!(true)),
        (&variable, "loop.variable_loops.surprise", json!(true)),
    ] {
        assert!(matches!(
            ModelConfig::from_json_value(replace(value.clone(), path, extra)),
            Err(ConfigError::Schema { path: p, .. }) if p == path
        ));
    }
    for (table, key, value) in [
        ("norm", "epsilon", "nan"),
        ("shape.attention", "rope_base", "inf"),
    ] {
        let text = format!("{QWEN}\n[{table}]\n{key} = {value}");
        assert!(matches!(
            ModelConfig::from_toml_str(&text),
            Err(ConfigError::Invalid { .. })
        ));
    }
    assert!(matches!(
        ModelConfig::from_toml_str(&format!("{QWEN}\nextra = 1")),
        Err(ConfigError::Schema { path, .. }) if path == "extra"
    ));
    assert!(matches!(
        ModelConfig::from_toml_str(&format!("{QWEN}\n[shape.attention]\nrope_layout = 0")),
        Err(ConfigError::Schema { path, .. }) if path == "shape.attention.rope_layout"
    ));
    assert!(matches!(
        ModelConfig::from_toml_str("shape = ["),
        Err(ConfigError::Toml(_))
    ));
}

#[test]
fn live_paths_cover_groups_and_optional_weights() {
    let dev = Device::flex();
    let micro = ModelConfig::profile_preset("micro").unwrap();
    let untied = ModelConfig::from_toml_str(
        "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n[embeddings]\ntied=false",
    )
    .unwrap();
    let delta = micro.shape().vocab_size as u64 * micro.shape().d_model as u64;
    assert_eq!(
        count_unique_parameters(&untied)
            .unwrap()
            .checked_sub(count_unique_parameters(&micro).unwrap())
            .unwrap()
            .get(),
        delta
    );
    let learned = LOOP.replace("base", "micro").replace(
        "injection = \"none\"",
        "injection = \"reinject\"\ninjection_alpha=0.1\ninjection_learned=true",
    );
    let loop_cfg = ModelConfig::from_toml_str(&learned).unwrap();
    let qwen = ModelConfig::from_toml_str(QWEN).unwrap();
    assert_eq!(
        count_unique_parameters(&qwen)
            .unwrap()
            .checked_sub(count_unique_parameters(&micro).unwrap())
            .unwrap()
            .get(),
        2 * 48 * 128
    );
    for cfg in [micro, untied, qwen, loop_cfg] {
        let layout = parameter_layout(&cfg).unwrap();
        let live = Model::new(&cfg, &InitConfig::default(), &dev)
            .unwrap()
            .parameter_paths();
        assert_eq!(layout.len(), live.len());
        let mut identities = HashSet::new();
        for (p, live) in layout.iter().zip(live) {
            assert_eq!(p.name, live.path);
            assert_eq!(p.shape, live.shape);
            assert_eq!(p.count, live.numel);
            assert!(identities.insert(live.id));
            assert_eq!(
                p.optimizer_group,
                if matches!(p.kind, ParamKind::MlpMatrix | ParamKind::AttentionMatrix) {
                    OptimGroup::Muon
                } else {
                    OptimGroup::AdamW
                }
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32, rng_algorithm: RngAlgorithm::ChaCha, rng_seed: RngSeed::Fixed(246),
        failure_persistence: None, ..ProptestConfig::default()
    })]

    #[test]
    fn generated_layout_matches_unique_live_parameters(
        family in 0..3usize,
        kv in 1..=3usize,
        group in 1..=3usize,
        pairs in 1..=3usize,
        mlp_width in 1..24usize,
        layers in 1..4u32,
        flags in any::<[bool; 4]>(),
    ) {
        let [tied, qk_norm, swiglu, learned] = flags;
        let n_layers = if family == 1 { layers + 2 } else { layers };
        let dh = 2*pairs;
        let hq = group*kv;
        let cfg = json!({
            "schema_version": 1,
            "family": (["dense", "loop", "qwen-compatible"][family]),
            "shape": {
                "vocab_size": 258, "d_model": hq*dh, "n_layers": n_layers,
                "n_q_heads": hq, "n_kv_heads": kv, "d_head": dh, "context_length": 8,
                "mlp": {"hidden": mlp_width, "activation": if family == 2 || swiglu { "swiglu" } else { "relu2" }},
                "attention": {"qk_norm": family == 2 || qk_norm}
            },
            "embeddings": {"tied": tied},
            "loop": (family == 1).then(|| json!({
                "prelude_layers": 1, "core_layers": layers, "coda_layers": 1,
                "max_inference_loops": 3, "train_loops": 2, "injection": "reinject",
                "injection_alpha": 0.1, "injection_learned": learned,
            })),
        });
        let cfg = ModelConfig::from_json_value(cfg).unwrap();
        let layout = parameter_layout(&cfg).unwrap();
        let live = Model::new(&cfg, &InitConfig::default(), &Device::flex()).unwrap().parameter_paths();
        prop_assert_eq!(layout.len(), live.len());
        let (mut names, mut ids) = (HashSet::new(), HashSet::new());
        let mut total = 0;
        for (spec, param) in layout.iter().zip(&live) {
            prop_assert!(names.insert(spec.name.as_str()) && ids.insert(param.id));
            prop_assert_eq!((&spec.name, &spec.shape, spec.count), (&param.path, &param.shape, param.numel));
            let elements = spec.shape.iter().map(|&x| x as u64).product::<u64>();
            prop_assert_eq!(spec.count.get(), elements);
            total += elements;
            let muon = matches!(spec.kind, ParamKind::AttentionMatrix | ParamKind::MlpMatrix);
            prop_assert_eq!(spec.optimizer_group == OptimGroup::Muon, muon);
            prop_assert_eq!(spec.optimizer_group == OptimGroup::AdamW, !muon);
        }
        prop_assert_eq!(count_unique_parameters(&cfg).unwrap().get(), total);
    }
}
