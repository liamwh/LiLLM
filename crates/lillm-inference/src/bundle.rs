//! Immutable FP32 SafeTensors bundles. The tensor container has no execution
//! graph; [`VerifiedBundle::load_model`] is the native LiLLM loader, not a
//! Transformers or llama.cpp checkpoint reader.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::{Device, Tensor};
use burn::tensor::{DType, TensorData};
use lillm_core::config::ModelConfig;
use lillm_core::model::{InitConfig, Model};
use lillm_core::registry::{ParamKind, ParamSpec, count_unique_parameters, parameter_layout};
use lillm_core::units::OptimizerStep;
use lillm_data::tokenizer::{BpeTokenizer, SpecialToken};
use safetensors::tensor::{self, Dtype, SafeTensors, TensorView, View};
use serde::de::{Error as _, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::capability::{self, ExportTarget};
pub use crate::export_support::{ExportError, LogitParity, Prefix};
use crate::export_support::{
    MAX_METADATA, MAX_WEIGHTS, ParityCheck, commit, digest, invalid, io, read_bounded, stage,
    write_file, write_json,
};

const FORMAT: &str = "lillm.bundle.v1";
const CONFIG: &str = "config.json";
const WEIGHTS: &str = "model.safetensors";
const TOKENIZER: &str = "tokenizer.json";
const TOKENIZER_MANIFEST: &str = "tokenizer_manifest.json";
const GENERATION: &str = "generation_config.json";
const MODEL_CARD: &str = "README.md";
const MANIFEST: &str = "manifest.json";
const FILES: [&str; 6] = [
    CONFIG,
    WEIGHTS,
    TOKENIZER,
    TOKENIZER_MANIFEST,
    GENERATION,
    MODEL_CARD,
];
const MAX_HEADER: usize = 1024 * 1024;

/// Lineage of unquantised model weights. Digests are lowercase SHA-256 hex.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Immutable snapshot or checkpoint identity.
    pub checkpoint_sha256: String,
    /// Last completed optimiser update at the source.
    pub step: OptimizerStep,
    /// Digest of source metrics, if available.
    pub metrics_sha256: Option<String>,
    /// Versioned derivation record for EMA or finite checkpoint-average weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_average: Option<serde_json::Value>,
    /// Weight and tokenizer licensing terms or caveat.
    pub licence: String,
}

/// Portable defaults for bounded greedy generation. Sampler settings for
/// separate stochastic jobs are not part of this bundle format.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationConfig {
    /// Maximum number of new tokens before the context bound is applied.
    pub max_new_tokens: u32,
    /// Fixed runtime recurrence count for the Loop family only.
    pub loop_count: Option<u32>,
}

/// The exact native architecture and logical aliases in `config.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Architecture {
    model: ModelConfig,
    aliases: BTreeMap<String, String>,
}

/// Source identification and checksum/parity evidence for an immutable bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    format: String,
    /// Version of the LiLLM writer.
    pub software_version: String,
    /// Explicit unquantised tensor dtype (`F32`).
    pub dtype: String,
    /// Canonical resolved architecture SHA-256.
    pub architecture_sha256: String,
    /// Content SHA-256 of `tokenizer.json`.
    pub tokenizer_sha256: String,
    /// Source provenance.
    pub source: Provenance,
    /// Control token IDs associated with the canonical tokenizer's spellings.
    pub special_tokens: BTreeMap<SpecialToken, u16>,
    /// SHA-256 of every bundle member other than this manifest itself.
    pub checksums: BTreeMap<String, String>,
    /// Bit-exact CPU FP32 logits from source snapshot versus native reload.
    pub native_parity: LogitParity,
}

/// Verified, owned snapshots of bundle contents. Derived writers consume these
/// bytes, not a second read of mutable paths or a live training module.
#[derive(Debug)]
pub struct VerifiedBundle {
    cfg: ModelConfig,
    tokenizer: BpeTokenizer,
    generation: GenerationConfig,
    weights: Vec<u8>,
    layout: Vec<ParamSpec>,
    manifest: Manifest,
    manifest_digest: String,
}

impl VerifiedBundle {
    /// Verifies checksums, config, tokenizer contract, and exact FP32 tensor
    /// inventory (names, dimensions, duplicates, finite values and byte bounds).
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, ExportError> {
        let dir = directory.as_ref();
        let manifest_bytes = read_bounded(&dir.join(MANIFEST), MAX_METADATA)?;
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
        if manifest.format != FORMAT
            || manifest.dtype != "F32"
            || manifest.software_version.is_empty()
            || manifest.checksums.len() != FILES.len()
            || manifest.native_parity.scores == 0
            || manifest.native_parity.rows == 0
            || manifest.native_parity.max_absolute_error != 0.0
            || manifest.native_parity.rms_error != 0.0
            || manifest.native_parity.greedy_matches != manifest.native_parity.rows
        {
            return Err(invalid(
                "unknown bundle format/dtype or invalid native parity evidence",
            ));
        }
        validate_provenance(&manifest.source)?;
        let checked = |name: &str, max| -> Result<Vec<u8>, ExportError> {
            let bytes = read_bounded(&dir.join(name), max)?;
            if manifest.checksums.get(name) != Some(&digest(&bytes)) {
                return Err(invalid(format!("SHA-256 mismatch for {name}")));
            }
            Ok(bytes)
        };
        let architecture: Architecture = serde_json::from_slice(&checked(CONFIG, MAX_METADATA)?)?;
        let cfg = architecture.model;
        let weight_bytes = payload_len(&cfg)?;
        let layout = parameter_layout(&cfg)?;
        if architecture.aliases != aliases(&layout) || cfg.digest() != manifest.architecture_sha256
        {
            return Err(invalid(
                "architecture digest or tied aliases do not match the model",
            ));
        }
        let generation: GenerationConfig =
            serde_json::from_slice(&checked(GENERATION, MAX_METADATA)?)?;
        validate_generation(&cfg, &generation)?;
        let tokenizer_json = checked(TOKENIZER, MAX_METADATA)?;
        let tokenizer_manifest = checked(TOKENIZER_MANIFEST, MAX_METADATA)?;
        if manifest.checksums.get(TOKENIZER) != Some(&manifest.tokenizer_sha256) {
            return Err(invalid("tokenizer digest does not match tokenizer.json"));
        }
        let tokenizer = BpeTokenizer::from_saved_bytes(&tokenizer_json, &tokenizer_manifest)?;
        if manifest.special_tokens != special_map(&tokenizer) {
            return Err(invalid("special token map does not match the tokenizer"));
        }
        capability::preflight(&cfg, &tokenizer, ExportTarget::SafeTensors)?;
        let card = checked(MODEL_CARD, MAX_METADATA)?;
        std::str::from_utf8(&card).map_err(|error| invalid(format!("model card text: {error}")))?;
        let weights = checked(WEIGHTS, weight_bytes + MAX_HEADER + 8)?;
        validate_weights(&weights, &layout)?;
        Ok(Self {
            cfg,
            tokenizer,
            generation,
            weights,
            layout,
            manifest,
            manifest_digest: digest(&manifest_bytes),
        })
    }

    /// Materialised architecture configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    /// Canonical native tokenizer reconstructed from authenticated bundle bytes.
    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }
    /// Portable generation defaults.
    pub fn generation(&self) -> &GenerationConfig {
        &self.generation
    }
    /// Source provenance, checksums and validation evidence.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }
    /// SHA-256 of the precise canonical manifest identifying this bundle.
    pub fn digest(&self) -> &str {
        &self.manifest_digest
    }

    /// Load an inference-only Burn FP32 model from the verified tensor snapshot.
    /// Parameter identity is fresh; use Burnpack rather than this interface to
    /// resume optimiser state.
    pub fn load_model(&self, device: &Device) -> Result<Model, ExportError> {
        reload(SafeTensors::deserialize(&self.weights)?, &self.cfg, device)
    }

    pub(crate) fn weights_bytes(&self) -> usize {
        self.weights.len()
    }

    pub(crate) fn tensors(&self) -> Result<SafeTensors<'_>, ExportError> {
        Ok(SafeTensors::deserialize(&self.weights)?)
    }
    pub(crate) fn layout(&self) -> &[ParamSpec] {
        &self.layout
    }
}

/// Write an FP32 model snapshot to a new directory. Publication happens only
/// after safe-parser validation and bit-exact CPU logits on all supplied probes.
/// The snapshot must already contain FP32 parameters; this function never
/// widens lower-precision weights and presents them as the FP32 reference.
pub fn publish(
    destination: impl AsRef<Path>,
    model: &Model,
    tokenizer: &BpeTokenizer,
    source: Provenance,
    generation: &GenerationConfig,
    probes: &[Prefix],
) -> Result<Manifest, ExportError> {
    let destination = destination.as_ref();
    let cfg = model.config();
    capability::preflight(cfg, tokenizer, ExportTarget::SafeTensors)?;
    validate_provenance(&source)?;
    validate_generation(cfg, generation)?;
    if !(1..=32).contains(&probes.len()) {
        return Err(invalid("native bundle verification needs 1 to 32 probes"));
    }
    let weight_bytes = payload_len(cfg)?;
    let layout = parameter_layout(cfg)?;
    let stage = stage(destination)?;
    let dir = stage.path();
    let weights_path = dir.join(WEIGHTS);
    let device = Device::flex();
    let source_model = model.clone().valid().to_device(&device);
    let mut captured = Capture::default();
    source_model.visit(&mut captured);
    if captured.duplicate
        || captured.data.len() != layout.len()
        || captured.ids.len() != layout.len()
    {
        return Err(invalid(
            "Burn visited missing, repeated or unexpected parameters",
        ));
    }
    for spec in &layout {
        let data = captured
            .data
            .get(&spec.name)
            .ok_or_else(|| invalid(format!("missing {}", spec.name)))?;
        if data.0.dtype() != DType::F32 || data.shape() != spec.shape {
            return Err(invalid(format!(
                "{} must be FP32 with shape {:?}",
                spec.name, spec.shape
            )));
        }
    }
    tensor::serialize_to_file(captured.data, None, &weights_path)?;
    File::open(&weights_path)
        .and_then(|f| f.sync_all())
        .map_err(io(&weights_path))?;
    let weights = read_bounded(&weights_path, weight_bytes + MAX_HEADER + 8)?;
    let restored = reload(validate_weights(&weights, &layout)?, cfg, &device)?;
    let mut parity = ParityCheck::new((0.0, 0.0));
    for probe in probes {
        let before = probe.native(&source_model, &device, generation.loop_count)?;
        let after = probe.native(&restored, &device, generation.loop_count)?;
        if before
            .iter()
            .zip(&after)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(ExportError::Parity(
                "SafeTensors reload changed an FP32 bit".into(),
            ));
        }
        parity.compare(&before, &after, cfg.shape().vocab_size)?;
    }
    write_json(
        &dir.join(CONFIG),
        &Architecture {
            model: cfg.clone(),
            aliases: aliases(&layout),
        },
    )?;
    write_file(&dir.join(TOKENIZER), &tokenizer.tokenizer_json()?)?;
    write_json(&dir.join(TOKENIZER_MANIFEST), &tokenizer.manifest()?)?;
    write_json(&dir.join(GENERATION), generation)?;
    write_file(&dir.join(MODEL_CARD), format!(
        "# LiLLM model\n\nLoad with `lillm_inference::bundle::VerifiedBundle::open` then `load_model`. \
        These FP32 weights contain no execution graph and cannot resume training. They are not \
        a Transformers or llama.cpp checkpoint.\n\nArchitecture: {:?}. Source step: {}.\n\nLicence: {}\n",
        cfg.family(), source.step, source.licence
    ).as_bytes())?;
    let checksums = FILES
        .into_iter()
        .map(|name| {
            let sha = if name == WEIGHTS {
                digest(&weights)
            } else {
                digest(&read_bounded(&dir.join(name), MAX_METADATA)?)
            };
            Ok((name.to_owned(), sha))
        })
        .collect::<Result<BTreeMap<_, _>, ExportError>>()?;
    let manifest = Manifest {
        format: FORMAT.into(),
        software_version: env!("CARGO_PKG_VERSION").into(),
        dtype: "F32".into(),
        architecture_sha256: cfg.digest(),
        tokenizer_sha256: checksums[TOKENIZER].clone(),
        source,
        special_tokens: special_map(tokenizer),
        checksums,
        native_parity: parity.finish(),
    };
    write_json(&dir.join(MANIFEST), &manifest)?;
    commit(stage, destination)?;
    Ok(manifest)
}

fn aliases(layout: &[ParamSpec]) -> BTreeMap<String, String> {
    layout
        .iter()
        .flat_map(|spec| spec.aliases.iter().map(|a| (a.clone(), spec.name.clone())))
        .collect()
}

fn special_map(tokenizer: &BpeTokenizer) -> BTreeMap<SpecialToken, u16> {
    tokenizer
        .specials()
        .iter()
        .map(|(token, _)| (token, token.id()))
        .collect()
}

fn validate_provenance(source: &Provenance) -> Result<(), ExportError> {
    let sha256 = |sha: &str| {
        sha.len() == 64
            && sha
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    if !sha256(&source.checkpoint_sha256)
        || source
            .metrics_sha256
            .as_deref()
            .is_some_and(|sha| !sha256(sha))
        || source.licence.trim().is_empty()
        || source.licence.len() > 4096
        || source.weight_average.as_ref().is_some_and(|value| {
            let anchor = match value
                .pointer("/variant/kind")
                .and_then(serde_json::Value::as_str)
            {
                Some("ema") => value.pointer("/variant/source"),
                Some("tail") => value
                    .pointer("/variant/sources")
                    .and_then(serde_json::Value::as_array)
                    .filter(|sources| (2..=16).contains(&sources.len()))
                    .and_then(|sources| sources.last())
                    .and_then(|source| source.get("checkpoint")),
                _ => None,
            };
            !anchor.is_some_and(|anchor| {
                anchor
                    .get("manifest_sha256")
                    .and_then(serde_json::Value::as_str)
                    == Some(source.checkpoint_sha256.as_str())
                    && anchor.get("step").and_then(serde_json::Value::as_u64)
                        == Some(source.step.get())
            })
        })
    {
        return Err(invalid(
            "source checkpoint/metrics digests, weight derivation or licence are invalid",
        ));
    }
    Ok(())
}

fn validate_generation(
    cfg: &ModelConfig,
    generation: &GenerationConfig,
) -> Result<(), ExportError> {
    capability::loop_count(cfg, generation.loop_count)?;
    if generation.max_new_tokens == 0
        || generation.max_new_tokens as usize > cfg.shape().context_length
    {
        return Err(invalid(
            "generation max_new_tokens must be in 1..=context_length",
        ));
    }
    Ok(())
}

fn payload_len(cfg: &ModelConfig) -> Result<usize, ExportError> {
    let n = count_unique_parameters(cfg)?.get();
    let bytes = n.checked_mul(4).and_then(|n| usize::try_from(n).ok());
    bytes
        .filter(|&n| n <= MAX_WEIGHTS)
        .ok_or_else(|| invalid("FP32 tensors exceed the bundle's 512 MiB limit"))
}

/// Parse header keys independently to reject duplicate names even when the
/// SafeTensors parser's internal map would otherwise keep only the last entry.
fn validate_weights<'a>(
    bytes: &'a [u8],
    layout: &[ParamSpec],
) -> Result<SafeTensors<'a>, ExportError> {
    struct UniqueKeys;
    impl<'de> Visitor<'de> for UniqueKeys {
        type Value = usize;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("unique tensor names")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<usize, A::Error> {
            let mut keys = BTreeSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if key == "__metadata__" || !keys.insert(key) {
                    return Err(A::Error::custom(
                        "duplicate tensor name or unexpected SafeTensors metadata",
                    ));
                }
                map.next_value::<IgnoredAny>()?;
            }
            Ok(keys.len())
        }
    }
    let header = bytes
        .get(..8)
        .and_then(|length| <[u8; 8]>::try_from(length).ok())
        .and_then(|length| usize::try_from(u64::from_le_bytes(length)).ok())
        .filter(|&n| n <= MAX_HEADER)
        .and_then(|n| bytes.get(8..8 + n))
        .ok_or_else(|| invalid("SafeTensors header is truncated or exceeds 1 MiB"))?;
    let count = serde::Deserializer::deserialize_map(
        &mut serde_json::Deserializer::from_slice(header),
        UniqueKeys,
    )?;
    if count != layout.len() {
        return Err(invalid("incorrect number of tensors"));
    }
    let tensors = SafeTensors::deserialize(bytes)?;
    for spec in layout {
        let tensor = tensors.tensor(&spec.name)?;
        if tensor.dtype() != Dtype::F32
            || tensor.shape() != spec.shape
            || floats(&tensor).any(|x| !x.is_finite())
        {
            return Err(invalid(format!(
                "invalid dtype, shape or finite values for {}",
                spec.name
            )));
        }
        if spec.kind == ParamKind::NgramTable
            && floats(&tensor).take(spec.shape[1]).any(|x| x != 0.0)
        {
            return Err(invalid(format!(
                "reserved row zero must be zero in {}",
                spec.name
            )));
        }
    }
    Ok(tensors)
}

fn floats<'a>(view: &'a TensorView<'_>) -> impl Iterator<Item = f32> + 'a {
    view.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
}

struct OwnedView(TensorData);
impl View for OwnedView {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }
    fn shape(&self) -> &[usize] {
        self.0.shape().as_slice()
    }
    fn data(&self) -> Cow<'_, [u8]> {
        if cfg!(target_endian = "little") {
            Cow::Borrowed(self.0.as_bytes())
        } else {
            Cow::Owned(
                self.0
                    .as_bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|&bytes| f32::from_ne_bytes(bytes).to_le_bytes())
                    .collect(),
            )
        }
    }
    fn data_len(&self) -> usize {
        self.0.as_bytes().len()
    }
}

#[derive(Default)]
struct Capture {
    path: String,
    data: BTreeMap<String, OwnedView>,
    ids: HashSet<ParamId>,
    duplicate: bool,
}
impl ModuleVisitor for Capture {
    fn enter_module(&mut self, name: &str, _: &str) {
        enter(&mut self.path, name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        exit(&mut self.path);
    }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.duplicate |= self
            .data
            .insert(self.path.clone(), OwnedView(param.val().into_data()))
            .is_some();
        self.ids.insert(param.id);
    }
}

fn enter(path: &mut String, field: &str) {
    if !path.is_empty() {
        path.push('.');
    }
    path.push_str(field);
}
fn exit(path: &mut String) {
    path.truncate(path.rfind('.').unwrap_or(0));
}

fn reload(
    tensors: SafeTensors<'_>,
    cfg: &ModelConfig,
    device: &Device,
) -> Result<Model, ExportError> {
    restore(cfg, device, tensors.len(), |path| {
        let tensor = tensors.tensor(path)?;
        let shape = tensor.shape().to_vec();
        Ok(if cfg!(target_endian = "little") {
            TensorData::from_bytes_vec(tensor.data().to_vec(), shape, DType::F32)
        } else {
            TensorData::new(floats(&tensor).collect::<Vec<_>>(), shape)
        })
    })
}

pub(crate) fn restore_weights(
    cfg: &ModelConfig,
    device: &Device,
    mut data: BTreeMap<String, TensorData>,
) -> Result<Model, ExportError> {
    payload_len(cfg)?;
    restore(cfg, device, data.len(), |path| {
        data.remove(path)
            .ok_or_else(|| invalid(format!("missing tensor {path}")))
    })
}

fn restore(
    cfg: &ModelConfig,
    device: &Device,
    remaining: usize,
    get: impl FnMut(&str) -> Result<TensorData, ExportError>,
) -> Result<Model, ExportError> {
    struct Restore<F> {
        get: F,
        path: String,
        error: Option<ExportError>,
        remaining: usize,
    }
    impl<F: FnMut(&str) -> Result<TensorData, ExportError>> ModuleMapper for Restore<F> {
        fn enter_module(&mut self, name: &str, _: &str) {
            enter(&mut self.path, name);
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            exit(&mut self.path);
        }
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if self.error.is_some() {
                return param;
            }
            let data = match (self.get)(&self.path) {
                Ok(data) => data,
                Err(error) => {
                    self.error = Some(error);
                    return param;
                }
            };
            param.map(|current| {
                if data.dtype() != DType::F32
                    || data.shape().as_slice() != current.dims()
                    || self.remaining == 0
                {
                    self.error = Some(invalid(format!(
                        "registry mismatch restoring {}",
                        self.path
                    )));
                    return current;
                }
                self.remaining -= 1;
                Tensor::from_data(data, &current.device())
            })
        }
    }
    let mut restore = Restore {
        get,
        path: String::new(),
        error: None,
        remaining,
    };
    let model = Model::new(cfg, &InitConfig::default(), device)?.map(&mut restore);
    if let Some(error) = restore.error {
        return Err(error);
    }
    if restore.remaining != 0 {
        return Err(invalid("native model missed registered parameters"));
    }
    Ok(model)
}
