//! Dynamic full-prefix ONNX (IR 9, opset 18, FP32 CPU). Inputs are `input_ids`
//! and `position_ids` (INT64) and `attention_mask` (BOOL), all `[B,T]`. Only
//! key validity and causal column order are supported, not packed documents.
//! Output `logits` is FP32 `[B,T,V]`, including defined padding rows. Token and
//! position IDs must be in `[0,V)` and `[0,context_length)` respectively, and
//! `1 <= T <= context_length`. Loop graphs fix R at creation and share physical
//! initialisers across applications. This is not a KV-cache graph.

mod graph;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use burn::prelude::Device;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Serialize;

use crate::bundle::{ExportError, LogitParity, Prefix, VerifiedBundle};
use crate::capability::{self, ExportTarget};
use crate::export_support::{
    FP32_TOLERANCE, MAX_METADATA, MAX_WEIGHTS, ParityCheck, argmax, commit, file_digest, invalid,
    runtime, stage, write_json,
};

const MODEL: &str = "model.onnx";
const ORT_VERSION: &str = "1.27.1";
const MAX_GRAPH: usize = MAX_WEIGHTS + MAX_METADATA;

/// Publication evidence for a graph executed by the pinned CPU runtime.
#[derive(Clone, Debug, Serialize)]
pub struct Manifest {
    format: &'static str,
    /// Immutable canonical bundle SHA-256.
    pub source_bundle_sha256: String,
    /// Canonical architecture SHA-256.
    pub architecture_sha256: String,
    /// Canonical tokenizer SHA-256. The graph accepts its IDs, not text.
    pub tokenizer_sha256: String,
    /// Validated ONNX operator set.
    pub opset: u64,
    /// Pinned ONNX Runtime package version.
    pub onnx_runtime: &'static str,
    /// ORT runtime build information.
    pub runtime_build: String,
    /// Fixed recurrence count, or `None` for the two dense families.
    pub loop_count: Option<u32>,
    /// Maximum supported position/sequence bound.
    pub context_length: usize,
    /// SHA-256 of `model.onnx`.
    pub sha256: String,
    /// Observed portable graph size, including weights, in bytes.
    pub bytes: u64,
    /// Logit gate across all probes and greedy steps.
    pub logits: LogitParity,
    /// Number of external CPU forward calls timed.
    pub calls: usize,
    /// Total measured ONNX forward wall time, excluding native checks and load.
    pub inference_micros: u64,
    /// Canonical raw prompt IDs used for the greedy probe.
    pub prompt_ids: Vec<u16>,
    /// Matched greedy tokens before an EOS/end-of-turn, context bound or tie.
    pub greedy_ids: Vec<u16>,
    /// A disagreement within top-score tie tolerance stopped the greedy probe.
    pub ambiguous_greedy_stop: bool,
}

/// Build, independently load and validate an ONNX graph before atomically
/// publishing it. Supply one-token, multi-token, multi-row and padded probes,
/// including a fully masked query, plus a short canonical UTF-8 prompt. Neither
/// CUDA nor a fallback to native inference is used for validation.
pub fn publish(
    destination: impl AsRef<Path>,
    source: &VerifiedBundle,
    loop_count: Option<u32>,
    probes: &[Prefix],
    prompt: &str,
) -> Result<Manifest, ExportError> {
    let destination = destination.as_ref();
    let cfg = source.config();
    capability::preflight(cfg, source.tokenizer(), ExportTarget::Onnx { loop_count })?;
    if !(1..=32).contains(&probes.len())
        || !probes.iter().any(|p| p.dims()[1] == 1)
        || (cfg.shape().context_length > 1 && !probes.iter().any(|p| p.dims()[1] > 1))
        || !probes.iter().any(|p| p.dims()[0] > 1)
        || !probes
            .iter()
            .any(|p| p.valid().chunks_exact(p.dims()[1]).any(|row| !row[0]))
    {
        return Err(invalid(
            "ONNX validation needs 1 to 32 probes covering B>1, T=1, longer T where legal, and a fully masked first query",
        ));
    }
    for probe in probes {
        probe.check(cfg)?;
    }
    if prompt.len() > 4096 {
        return Err(invalid("ONNX validation prompt exceeds 4096 bytes"));
    }
    let prompt_ids = source.tokenizer().try_encode(prompt)?;
    let initial = Prefix::unpadded(&prompt_ids)?;
    initial.check(cfg)?;
    if source.tokenizer().decode(&prompt_ids, false)? != prompt {
        return Err(ExportError::Parity(
            "canonical prompt did not round-trip".into(),
        ));
    }
    let environment = environment()?;
    let stage = stage(destination)?;
    let dir = stage.path();
    let model_path = dir.join(MODEL);
    graph::write(&model_path, source, loop_count)?;
    let (sha256, bytes) = file_digest(&model_path, MAX_GRAPH)?;
    let mut session = Session::builder(environment)
        .map_err(runtime)?
        .with_no_environment_execution_providers()
        .map_err(runtime)?
        .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
        .map_err(runtime)?
        .with_intra_threads(1)
        .map_err(runtime)?
        .with_inter_threads(1)
        .map_err(runtime)?
        .commit_from_file(&model_path)
        .map_err(runtime)?;
    if !session.inputs().iter().map(ort::value::Outlet::name).eq([
        "input_ids",
        "attention_mask",
        "position_ids",
    ]) || !session
        .outputs()
        .iter()
        .map(ort::value::Outlet::name)
        .eq(["logits"])
    {
        return Err(runtime(
            "ONNX input or output names differ from the graph contract",
        ));
    }
    let device = Device::flex();
    let native = source.load_model(&device)?;
    let vocab = cfg.shape().vocab_size;
    let mut parity = ParityCheck::new(FP32_TOLERANCE);
    let mut total_micros = 0u64;
    let mut calls = 0;
    let mut compare = |prefix: &Prefix| -> Result<(usize, usize), ExportError> {
        let expected = prefix.native(&native, &device, loop_count)?;
        let [b, t] = prefix.dims();
        let ids = TensorRef::from_array_view(([b, t], prefix.ids())).map_err(runtime)?;
        let validity = TensorRef::from_array_view(([b, t], prefix.valid())).map_err(runtime)?;
        let positions =
            TensorRef::from_array_view(([b, t], prefix.positions())).map_err(runtime)?;
        let start = Instant::now();
        let outputs = session
            .run(ort::inputs![ids, validity, positions])
            .map_err(runtime)?;
        total_micros =
            total_micros.saturating_add(start.elapsed().as_micros().try_into().unwrap_or(u64::MAX));
        calls += 1;
        let (shape, scores) = outputs
            .get("logits")
            .ok_or_else(|| runtime("ONNX returned no logits"))?
            .try_extract_tensor::<f32>()
            .map_err(runtime)?;
        if **shape != [b as i64, t as i64, vocab as i64] {
            return Err(ExportError::Parity(format!(
                "ONNX output was {shape}, expected [{b}, {t}, {vocab}]"
            )));
        }
        parity.compare(&expected, scores, vocab)?;
        Ok((
            argmax(&expected[expected.len() - vocab..]),
            argmax(&scores[scores.len() - vocab..]),
        ))
    };
    for probe in probes {
        compare(probe)?;
    }
    let mut sequence = prompt_ids.clone();
    let mut greedy_ids = Vec::new();
    let mut ambiguous_greedy_stop = false;
    let limit = 3.min(source.generation().max_new_tokens as usize);
    for _ in 0..limit {
        let (reference, observed) = compare(&Prefix::unpadded(&sequence)?)?;
        if reference != observed {
            ambiguous_greedy_stop = true;
            break;
        }
        if sequence.len() == cfg.shape().context_length {
            break;
        }
        let id = observed as u16;
        greedy_ids.push(id);
        if [source.tokenizer().eos_id(), source.tokenizer().sep_id()].contains(&id) {
            break;
        }
        sequence.push(id);
    }
    let report = Manifest {
        format: "lillm.onnx.v1",
        source_bundle_sha256: source.digest().into(),
        architecture_sha256: source.manifest().architecture_sha256.clone(),
        tokenizer_sha256: source.manifest().tokenizer_sha256.clone(),
        opset: graph::OPSET,
        onnx_runtime: ORT_VERSION,
        runtime_build: ort::info().into(),
        loop_count,
        context_length: cfg.shape().context_length,
        sha256,
        bytes,
        logits: parity.finish(),
        calls,
        inference_micros: total_micros,
        prompt_ids,
        greedy_ids,
        ambiguous_greedy_stop,
    };
    write_json(&dir.join("manifest.json"), &report)?;
    commit(stage, destination)?;
    Ok(report)
}

fn environment() -> Result<&'static ort::environment::Environment, ExportError> {
    // ORT allows a single environment per process. Keeping a strong reference
    // also keeps the default environment alive between sequential exports.
    static RUNTIME: OnceLock<Result<(PathBuf, ort::environment::Environment), String>> =
        OnceLock::new();
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|p| !p.is_empty())
        .ok_or_else(|| {
            runtime("set ORT_DYLIB_PATH to the pinned CPU ONNX Runtime from nix develop")
        })?;
    let canonical = std::fs::canonicalize(path).map_err(runtime)?;
    let name = canonical.file_name().and_then(|p| p.to_str());
    if !name.is_some_and(|p| {
        p == format!("libonnxruntime.so.{ORT_VERSION}")
            || p == format!("libonnxruntime.{ORT_VERSION}.dylib")
    }) {
        return Err(runtime(format!(
            "expected ONNX Runtime {ORT_VERSION}, got {}",
            canonical.display()
        )));
    }
    let (loaded_path, environment) = RUNTIME
        .get_or_init(|| {
            let environment = ort::init_from(&canonical)
                .map_err(|error| error.to_string())?
                .with_name("lillm-export-cpu")
                .build()
                .map_err(|error| error.to_string())?;
            Ok((canonical.clone(), environment))
        })
        .as_ref()
        .map_err(runtime)?;
    if *loaded_path != canonical {
        return Err(runtime(
            "ONNX Runtime path changed after process initialisation",
        ));
    }
    Ok(environment)
}
