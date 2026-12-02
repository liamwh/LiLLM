//! Bounded CPU fixtures; requires the two pinned runtimes from the CPU Nix
//! shell for ORT and GGUF tests. Missing runtimes fail rather than skip.
//! Parity evidence is printed so it lands in the test log (A23/A24).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use std::path::Path;

use approx::assert_abs_diff_eq;
use burn::module::Module;
use burn::optim::{GradientsParams, SgdConfig};
use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use lillm_core::config::{Family, ModelConfig, Profile};
use lillm_core::loss::masked_cross_entropy;
use lillm_core::model::{ForwardInput, InitConfig, Model};
use lillm_core::units::OptimizerStep;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile};
use lillm_inference::bundle::{
    self, ExportError, GenerationConfig, Prefix, Provenance, VerifiedBundle,
};
use lillm_inference::capability::{ExportTarget, GgufPrecision, Unsupported, preflight};
use lillm_inference::{gguf, onnx};
use prost::Message;
use serde_json::json;
use sha2::{Digest, Sha256};

fn tokenizer(profile: PretokenizerProfile) -> BpeTokenizer {
    let corpus = [
        " A small fox says hello! \n Look, two foxes and one dog.",
        " A small fox says hello! \n Look, two foxes and one dog.",
        "  café, 中文; 🦊! १२३ \nthere's a small FOX",
        "  café, 中文; 🦊! १२३ \nthere's a small FOX",
    ];
    BpeTokenizer::train(&corpus, 512, profile).unwrap()
}

fn config(vocab: usize, family: &str, width: usize, activation: &str, tied: bool) -> ModelConfig {
    let (layers, loops) = if family == "loop" {
        (
            3,
            json!({"prelude_layers":1,"core_layers":1,"coda_layers":1,"train_loops":2,
            "max_inference_loops":3,"injection":"reinject","injection_alpha":0.26,"injection_learned":true}),
        )
    } else {
        (2, serde_json::Value::Null)
    };
    let mut value = json!({"schema_version":1,"family":family,"shape":{
        "vocab_size":vocab,"d_model":width,"n_layers":layers,"n_q_heads":4,
        "n_kv_heads":2,"d_head":width/4,"context_length":32,
        "mlp":{"activation":activation,"hidden":if width == 256 { 256 } else { 64 }}},
        "embeddings":{"tied":tied}});
    if !loops.is_null() {
        value["loop"] = loops;
    }
    ModelConfig::from_json_value(value).unwrap()
}

fn probes(context: usize) -> [Prefix; 3] {
    [
        Prefix::unpadded(&[b'a'.into()]).unwrap(),
        Prefix::new(
            2,
            4,
            vec![42, 17, 91, 256, 256, 37, 256, 49],
            vec![0, 5, 3, 0, 0, 4, 1, 7],
            vec![true, true, true, false, false, true, false, true],
        )
        .unwrap(),
        Prefix::new(
            1,
            context,
            (0..context as i64).collect(),
            (0..context as i64).rev().collect(),
            vec![true; context],
        )
        .unwrap(),
    ]
}

fn source(step: u64) -> Provenance {
    Provenance {
        checkpoint_sha256: hex::encode(Sha256::digest(format!("local fixture step {step}"))),
        step: OptimizerStep::new(step),
        metrics_sha256: None,
        weight_average: None,
        licence: "Original local test fixture".into(),
    }
}

fn canonical(
    path: &Path,
    model: &Model,
    tokenizer: &BpeTokenizer,
    loops: Option<u32>,
    step: u64,
) -> VerifiedBundle {
    let report = bundle::publish(
        path,
        model,
        tokenizer,
        source(step),
        &GenerationConfig {
            max_new_tokens: 3,
            loop_count: loops,
        },
        &probes(model.config().shape().context_length),
    )
    .unwrap();
    assert_eq!(
        report.native_parity.max_absolute_error, 0.0,
        "native SafeTensors logits must be bit-exact"
    );
    VerifiedBundle::open(path).unwrap()
}

#[test]
fn canonical_reloads_parameters_and_rejects_bad_snapshots() {
    let root = tempfile::tempdir().unwrap();
    let tokenizer = tokenizer(PretokenizerProfile::LillmDefault);
    let mut micro = serde_json::to_value(ModelConfig::preset(Profile::Micro)).unwrap();
    micro["shape"]["vocab_size"] = json!(tokenizer.vocab_size());
    let cfg = ModelConfig::from_json_value(micro).unwrap();
    let device = Device::flex();
    let model = Model::new(&cfg, &InitConfig::default(), &device).unwrap();
    let path = root.path().join("bundle");
    let bundle = canonical(&path, &model, &tokenizer, None, 0);
    let restored = bundle.load_model(&device).unwrap();
    let parameter_names = |m: &Model| {
        m.parameter_paths()
            .into_iter()
            .map(|p| p.path)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        parameter_names(&restored),
        parameter_names(&model),
        "reload keeps unique parameter inventory"
    );
    assert!(
        !parameter_names(&restored)
            .iter()
            .any(|name| name == "output"),
        "tied head is an alias, not a duplicate tensor"
    );
    assert_eq!(
        bundle.tokenizer().try_encode(" café").unwrap(),
        tokenizer.try_encode(" café").unwrap(),
        "reload uses the canonical tokenizer"
    );
    assert!(
        matches!(
            bundle::publish(
                &path,
                &model,
                &tokenizer,
                source(0),
                bundle.generation(),
                &probes(4)
            ),
            Err(ExportError::Io { .. })
        ),
        "a retry may not replace an immutable directory"
    );

    let weights = path.join("model.safetensors");
    let valid = std::fs::read(&weights).unwrap();
    let mut changed = valid.clone();
    *changed.last_mut().unwrap() ^= 1;
    std::fs::write(&weights, &changed).unwrap();
    assert!(
        VerifiedBundle::open(&path)
            .unwrap_err()
            .to_string()
            .contains("SHA-256 mismatch"),
        "check exact checksum before parsing"
    );

    // Recompute the file hash to reach format validation; malformed weights
    // must not be accepted just because the checksum is internally consistent.
    let len = u64::from_le_bytes(valid[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&valid[8..8 + len]).unwrap().trim_end();
    let (last_name, last_info) = serde_json::from_str::<serde_json::Value>(header)
        .unwrap()
        .as_object()
        .unwrap()
        .iter()
        .next_back()
        .map(|(k, v)| (k.clone(), v.clone()))
        .unwrap();
    let duplicate = format!(
        "{},{}:{}}}",
        &header[..header.len() - 1],
        serde_json::to_string(&last_name).unwrap(),
        last_info
    );
    let mut changed = (duplicate.len() as u64).to_le_bytes().to_vec();
    changed.extend(duplicate.as_bytes());
    changed.extend(&valid[8 + len..]);
    std::fs::write(&weights, &changed).unwrap();
    let manifest = path.join("manifest.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    metadata["checksums"]["model.safetensors"] = hex::encode(Sha256::digest(&changed)).into();
    std::fs::write(&manifest, serde_json::to_vec(&metadata).unwrap()).unwrap();
    assert!(
        VerifiedBundle::open(&path)
            .unwrap_err()
            .to_string()
            .contains("duplicate tensor name"),
        "reject duplicate SafeTensors keys, even with a matching checksum"
    );
}

#[test]
fn unsupported_export_configuration_names_its_reason() {
    let tokenizer = tokenizer(PretokenizerProfile::LillmDefault);
    let dense = config(tokenizer.vocab_size(), "dense", 48, "relu2", true);
    let loops = config(tokenizer.vocab_size(), "loop", 48, "relu2", true);
    let qwen = config(
        tokenizer.vocab_size(),
        "qwen-compatible",
        48,
        "swiglu",
        true,
    );
    assert_eq!(
        preflight(&dense, &tokenizer, ExportTarget::Gguf(GgufPrecision::F32)),
        Err(Unsupported::GgufArchitecture(Family::Dense)),
        "native architecture is not relabelled"
    );
    assert_eq!(
        preflight(&qwen, &tokenizer, ExportTarget::Gguf(GgufPrecision::F32)),
        Err(Unsupported::GgufTokenizer),
        "Qwen tokenizer contract is mandatory"
    );
    assert_eq!(
        preflight(&loops, &tokenizer, ExportTarget::Onnx { loop_count: None }),
        Err(Unsupported::LoopDepth {
            max: 3,
            requested: None
        }),
        "ONNX requires an explicit fixed recurrence"
    );
}

#[test]
fn ort_executes_dynamic_dense_and_shared_fixed_loop_graphs() {
    let root = tempfile::tempdir().unwrap();
    let tokenizer = tokenizer(PretokenizerProfile::LillmDefault);
    let device = Device::flex();
    for (family, activation, tied, depth) in [
        ("dense", "relu2", true, None),
        ("dense", "swiglu", false, None),
        ("loop", "relu2", true, Some(1)),
        ("loop", "relu2", true, Some(3)),
    ] {
        let cfg = config(tokenizer.vocab_size(), family, 48, activation, tied);
        let model = Model::new(&cfg, &InitConfig::default(), &device).unwrap();
        let key = format!("{family}-{activation}-{depth:?}");
        let bundle = canonical(
            &root.path().join(format!("{key}-bundle")),
            &model,
            &tokenizer,
            depth,
            0,
        );
        let output = root.path().join(&key);
        let report = onnx::publish(&output, &bundle, depth, &probes(32), " A small fox!").unwrap();
        assert_eq!(report.loop_count, depth, "report the precise unroll depth");
        assert!(
            report.logits.rows >= 41,
            "runtime exercised T=1, B=2 and the full context boundary"
        );
        assert!(
            report.logits.max_absolute_error < 2e-5,
            "observed FP32 difference: {:?}",
            report.logits
        );
        assert!(
            report.greedy_ids.len() >= 2 && !report.ambiguous_greedy_stop,
            "greedy replay must make multiple independent decisions"
        );
        let shape = inspect_graph(&output.join("model.onnx"));
        assert_eq!(
            shape
                .initializers
                .iter()
                .filter(|p| p.name == "token_embd")
                .count(),
            1,
            "single physical embedding initializer"
        );
        assert_eq!(
            shape.initializers.iter().any(|p| p.name == "output"),
            !tied,
            "untied output is a distinct initializer"
        );
        if let Some(depth) = depth {
            let core = shape
                .nodes
                .iter()
                .find(|n| n.inputs == ["blocks.1.attn_q"])
                .unwrap();
            assert_eq!(
                shape
                    .initializers
                    .iter()
                    .filter(|p| p.name == "blocks.1.attn_q")
                    .count(),
                1,
                "only one core copy on disk"
            );
            assert_eq!(
                shape
                    .nodes
                    .iter()
                    .filter(|n| n.op == "MatMul" && n.inputs.contains(&core.output[0]))
                    .count(),
                depth as usize,
                "each recurrence reuses that physical core matrix"
            );
        }
        assert_eq!(
            std::fs::metadata(output.join("model.onnx")).unwrap().len(),
            report.bytes,
            "measure the real graph file"
        );
    }
}

#[test]
fn trained_qwen_logits_and_native_gguf_quantisers() {
    let root = tempfile::tempdir().unwrap();
    let tokenizer = tokenizer(PretokenizerProfile::Qwen2);
    assert!(
        !tokenizer.merges().is_empty(),
        "fixture is locally trained BPE, not just a byte tokenizer"
    );
    let cfg = config(
        tokenizer.vocab_size(),
        "qwen-compatible",
        256,
        "swiglu",
        true,
    );
    let model = trained_model(&cfg, &tokenizer);
    let bundle = canonical(&root.path().join("trained"), &model, &tokenizer, None, 3);
    let onnx = onnx::publish(
        root.path().join("trained-onnx"),
        &bundle,
        None,
        &probes(32),
        " Look, two foxes!",
    )
    .unwrap();
    assert!(
        onnx.logits.max_absolute_error < 3e-5,
        "trained Qwen ONNX FP32 difference: {:?}",
        onnx.logits
    );
    let prompts = [
        gguf::Probe {
            text: " A fox sees two dogs.",
            parse_special: false,
            score: true,
        },
        gguf::Probe {
            text: "  café, 中文; 🦊! १२३\n",
            parse_special: false,
            score: true,
        },
        gguf::Probe {
            text: "<|im_start|>user\nHi!<|im_end|>",
            parse_special: true,
            score: false,
        },
        gguf::Probe {
            text: "<|im_start|>user\nHi!<|im_end|>",
            parse_special: false,
            score: false,
        },
    ];
    let mut sizes = Vec::new();
    for precision in [GgufPrecision::F32, GgufPrecision::Q8_0, GgufPrecision::Q4KM] {
        let output = root.path().join(format!("gguf-{precision:?}"));
        let report = gguf::publish(&output, &bundle, precision, &prompts).unwrap();
        assert!(
            report.fp32_parity.max_absolute_error < 3e-5,
            "raw llama.cpp scores differ: {:?}",
            report.fp32_parity
        );
        assert!(
            report.quality.loss_tokens >= 2
                && report.quality.loss_bytes >= report.quality.loss_tokens,
            "measure held-out suffix loss and bytes"
        );
        assert!(
            report.quality.runtime_loss.is_finite() && report.quality.runtime_bpb.is_finite(),
            "report real evaluation loss and BPB"
        );
        assert!(
            !report.probes[0].runtime_greedy_ids.is_empty(),
            "external decoder must actually generate tokens"
        );
        assert!(
            report.probes[2].prompt_ids.contains(&tokenizer.sep_id())
                && !report.probes[3].prompt_ids.contains(&tokenizer.sep_id()),
            "same raw control spelling must honour parse_special"
        );
        match precision {
            GgufPrecision::F32 => {
                assert_eq!(
                    report.probes[0].runtime_greedy_ids, report.probes[0].native_greedy_ids,
                    "independent FP32 greedy must match"
                );
                assert_abs_diff_eq!(
                    report.quality.native_loss,
                    report.quality.runtime_loss,
                    epsilon = 2e-6
                );
            }
            GgufPrecision::Q8_0 => assert!(
                report.tensor_types.contains_key("q8_0"),
                "quantiser emitted actual Q8_0 blocks"
            ),
            GgufPrecision::Q4KM => assert!(
                report.tensor_types.contains_key("q4_k"),
                "eligible shape exercises K-quants without fallback"
            ),
        }
        sizes.push(report.bytes);
        std::println!(
            "{precision:?}: fp32 max={}, nll={} vs {}, bpb={}, top={}/{}, bytes={}, decode={}us",
            report.fp32_parity.max_absolute_error,
            report.quality.runtime_loss,
            report.quality.native_loss,
            report.quality.runtime_bpb,
            report.quality.top_token_matches,
            report.quality.rows,
            report.bytes,
            report.inference_micros
        );
    }
    assert!(
        sizes[0] > sizes[1] && sizes[1] > sizes[2],
        "real GGUF file sizes decrease across quantisation levels: {sizes:?}"
    );
    let unaligned = config(
        tokenizer.vocab_size(),
        "qwen-compatible",
        48,
        "swiglu",
        true,
    );
    assert!(
        matches!(
            preflight(
                &unaligned,
                &tokenizer,
                ExportTarget::Gguf(GgufPrecision::Q4KM)
            ),
            Err(Unsupported::QuantisationWidth { multiple: 256, .. })
        ),
        "unaligned model is rejected rather than quantised as a different type"
    );
}

fn trained_model(cfg: &ModelConfig, tokenizer: &BpeTokenizer) -> Model {
    let device = Device::flex().autodiff();
    let mut model = Model::new(cfg, &InitConfig::default(), &device).unwrap();
    let ids = tokenizer.try_encode(" A small fox says hello!").unwrap();
    let t = ids.len() - 1;
    let loss = |m: &Model| {
        let ids_tensor = |seq: &[u16]| {
            Tensor::from_data(
                TensorData::new(seq.iter().copied().map(i32::from).collect(), [1, t]),
                &device,
            )
        };
        let logits = m
            .forward(ForwardInput {
                token_ids: ids_tensor(&ids[..t]),
                position_ids: Tensor::from_data(
                    TensorData::new((0..t as i32).collect(), [1, t]),
                    &device,
                ),
                attention_mask: Tensor::from_data(
                    TensorData::new(vec![true; t * t], [1, 1, t, t]),
                    &device,
                ),
                loop_count: None,
            })
            .unwrap()
            .logits;
        masked_cross_entropy(
            logits,
            ids_tensor(&ids[1..]),
            Tensor::from_data(TensorData::new(vec![true; t], [1, t]), &device),
        )
        .unwrap()
        .loss
    };
    let initial = loss(&model).into_scalar::<f32>();
    let mut optimiser = SgdConfig::new().init();
    for _ in 0..3 {
        let grads = GradientsParams::from_grads(loss(&model).backward(), &model);
        model = optimiser.step(0.005, model, grads);
    }
    let trained = loss(&model).into_scalar::<f32>();
    assert!(
        trained < initial,
        "local fixture must actually learn: {initial} -> {trained}"
    );
    model.valid()
}

#[derive(Clone, PartialEq, Message)]
struct ProtoModel {
    #[prost(message, optional, tag = "7")]
    graph: Option<ProtoGraph>,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoGraph {
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<ProtoNode>,
    #[prost(message, repeated, tag = "5")]
    initializers: Vec<ProtoName>,
    #[prost(message, repeated, tag = "11")]
    inputs: Vec<ProtoValue>,
    #[prost(message, repeated, tag = "12")]
    outputs: Vec<ProtoValue>,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoNode {
    #[prost(string, repeated, tag = "1")]
    inputs: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(string, tag = "4")]
    op: String,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoName {
    #[prost(string, tag = "8")]
    name: String,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoValue {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    ty: Option<ProtoType>,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoType {
    #[prost(message, optional, tag = "1")]
    tensor: Option<ProtoTensorType>,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoTensorType {
    #[prost(int32, tag = "1")]
    elem: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<ProtoShape>,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoShape {
    #[prost(message, repeated, tag = "1")]
    dims: Vec<ProtoDim>,
}
#[derive(Clone, PartialEq, Message)]
struct ProtoDim {
    #[prost(int64, tag = "1")]
    fixed: i64,
    #[prost(string, tag = "2")]
    symbol: String,
}
fn inspect_graph(path: &Path) -> ProtoGraph {
    let bytes = std::fs::read(path).unwrap();
    let graph = ProtoModel::decode(bytes.as_slice()).unwrap().graph.unwrap();
    let signature = |value: &ProtoValue| {
        let tensor = value.ty.as_ref().unwrap().tensor.as_ref().unwrap();
        let axes = tensor
            .shape
            .as_ref()
            .unwrap()
            .dims
            .iter()
            .map(|d| d.symbol.clone())
            .collect::<Vec<_>>();
        (value.name.clone(), tensor.elem, axes)
    };
    for (value, (name, dtype)) in
        graph
            .inputs
            .iter()
            .zip([("input_ids", 7), ("attention_mask", 9), ("position_ids", 7)])
    {
        assert_eq!(
            signature(value),
            (name.into(), dtype, vec!["batch".into(), "sequence".into()]),
            "check the ONNX graph's declared input signature"
        );
    }
    assert_eq!(
        signature(&graph.outputs[0]),
        (
            "logits".into(),
            1,
            vec!["batch".into(), "sequence".into(), String::new()]
        ),
        "logits have FP32 dynamic batch and sequence plus fixed vocabulary"
    );
    graph
}

#[cfg(feature = "burn-capture-probe")]
#[test]
fn burn_capture_runtime_probe() {
    use burn_onnx::export::{AxisSpec, InputSpec, OnnxExporter};

    let device = Device::flex();
    let mut micro = serde_json::to_value(ModelConfig::preset(Profile::Micro)).unwrap();
    let tokenizer = tokenizer(PretokenizerProfile::LillmDefault);
    micro["shape"]["vocab_size"] = json!(tokenizer.vocab_size());
    let dense = ModelConfig::from_json_value(micro).unwrap();
    let fixed = config(tokenizer.vocab_size(), "loop", 48, "relu2", true);
    for (cfg, depth) in [(dense, None), (fixed, Some(3))] {
        let model = Model::new(&cfg, &InitConfig::default(), &device).unwrap();
        let input = |b: usize, t: usize| {
            (
                Tensor::zeros([b, t], &device),
                Tensor::zeros([b, t], &device),
                Tensor::from_data(
                    TensorData::new(vec![true; b * t * t], [b, 1, t, t]),
                    &device,
                ),
            )
        };
        let forward = |m: &Model, (token_ids, position_ids, attention_mask)| {
            m.forward(ForwardInput {
                token_ids,
                position_ids,
                attention_mask,
                loop_count: depth,
            })
            .unwrap()
            .logits
        };
        let exporter = OnnxExporter::new();
        let static_capture = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            exporter.export(&model, input(1, 2), forward)
        }));
        let axes = |names: &[&str]| {
            InputSpec::new(
                names
                    .iter()
                    .map(|&name| {
                        if name == "1" {
                            AxisSpec::Static
                        } else {
                            AxisSpec::dynamic(name)
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let dynamic_capture = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            exporter.export_dynamic(
                &model,
                input(1, 2),
                input(2, 3),
                &[
                    axes(&["batch", "time"]),
                    axes(&["batch", "time"]),
                    axes(&["batch", "1", "time", "time"]),
                ],
                forward,
            )
        }));
        for (variant, result) in [("static", static_capture), ("dynamic", dynamic_capture)] {
            let reason = match result {
                Ok(Err(error)) => error.to_string(),
                Err(payload) => payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).into()))
                    .unwrap_or_default(),
                Ok(Ok(_)) => panic!(
                    "Burn {variant} capture succeeded; qualify that candidate in ORT before updating this evidence test"
                ),
            };
            assert!(
                !reason.is_empty(),
                "capture failed with observable evidence"
            );
            std::println!("Burn capture {:?} {variant}: {reason}", cfg.family());
        }
    }
}
