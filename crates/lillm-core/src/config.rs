//! Validated, materialised architecture configuration.

use rand::Rng;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Failure to decode or validate an architecture configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// The TOML document is malformed, with its source line and column.
    #[error("invalid model TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// Missing, unknown or incorrectly typed field.
    #[error("{path}: {message}")]
    Schema {
        /// Full dotted field path, or `$` for the whole document.
        path: String,
        /// Deserialization failure.
        message: String,
    },
    /// The materialised configuration cannot be encoded as TOML.
    #[error("cannot encode model TOML: {0}")]
    Encode(#[from] toml::ser::Error),
    /// An architecture constraint was violated.
    #[error("{path}: {message}")]
    Invalid {
        /// Dotted path to the offending field.
        path: &'static str,
        /// Constraint that the value must satisfy.
        message: &'static str,
    },
}

pub(crate) fn invalid(path: &'static str, message: &'static str) -> ConfigError {
    ConfigError::Invalid { path, message }
}

/// Supported decoder families.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Family {
    /// Native decoder with one application per block.
    Dense,
    /// Native decoder with shared core blocks.
    Loop,
    /// Qwen3 dense graph: split-half RoPE, Q/K RMS scales and bias-free SwiGLU
    /// [R04]. GGUF interoperability against the pinned llama.cpp build [R45]
    /// also depends on the exporter and tokenizer, outside this crate.
    QwenCompatible,
}

/// Starting dimensions, independently of the architecture family.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// Mathematical fixture.
    Micro,
    /// Pipeline fixture.
    Tiny,
    /// Research screening.
    Small,
    /// Confirmation.
    Medium,
    /// Main training candidate.
    Base,
}

impl Profile {
    /// Parse the case-sensitive configuration preset name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "micro" => Some(Self::Micro),
            "tiny" => Some(Self::Tiny),
            "small" => Some(Self::Small),
            "medium" => Some(Self::Medium),
            "base" => Some(Self::Base),
            _ => None,
        }
    }
}

/// MLP activation and matrix topology.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Activation {
    /// Squared rectifier and two matrices.
    Relu2,
    /// SiLU-gated linear product and three matrices.
    Swiglu,
}

/// Normalisation at the input of both attention and the MLP.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PreNorm {
    /// Standard pre-RMSNorm, also used by legacy configs that omit this field.
    #[default]
    Rms,
    /// Low-rank self-gating after pre-RMSNorm.
    Gated,
}

impl PreNorm {
    fn is_rms(&self) -> bool {
        *self == Self::Rms
    }
}

/// State carried across attention and MLP sublayers.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Residual {
    /// One ordinary residual stream.
    #[default]
    Standard,
    /// Multiple branches with token-local gated reads and writes.
    GatedBranches,
}

impl Residual {
    fn is_standard(&self) -> bool {
        *self == Self::Standard
    }
}

/// Whether to augment token embeddings with causal hashed n-gram memory.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NgramMemory {
    /// Plain token embeddings.
    #[default]
    Off,
    /// Independent hashed tables and one input projection.
    Hashed,
}

impl NgramMemory {
    fn is_off(&self) -> bool {
        *self == Self::Off
    }
}

/// Fixed-width hash family used for the bucket mapping.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NgramHash {
    /// FNV-1a with a 64-bit state and little-endian inputs.
    #[default]
    Fnv1a64,
}

/// Site of the single projected memory addition.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NgramInjection {
    /// Add to the token embedding before the first dense or prelude block.
    #[default]
    Input,
}

/// Materialised hashed memory configuration. `buckets` is aligned with
/// `orders` and counts usable rows, excluding reserved zero rows.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct HashedNgramConfig {
    /// Enabled orders in ascending order, also the concatenation order.
    pub orders: Vec<u8>,
    /// Usable buckets per order.
    pub buckets: Vec<u32>,
    /// Number of elements in each embedding row.
    pub width: usize,
    /// Stable hash algorithm.
    pub hash_algorithm: NgramHash,
    /// Version of the byte framing and bucket mapping.
    pub hash_version: u32,
    /// Explicit experiment seed; independent of weight initialisation.
    pub seed: u64,
    /// Site of the memory addition.
    pub injection: NgramInjection,
    /// Version of the causal history and injection convention.
    pub injection_version: u32,
}

impl HashedNgramConfig {
    pub(crate) fn tables(&self) -> impl Iterator<Item = (u8, u32)> + '_ {
        self.orders
            .iter()
            .copied()
            .zip(self.buckets.iter().copied())
    }

    pub(crate) fn projection_width(&self) -> usize {
        self.orders.len() * self.width
    }

    pub(crate) fn max_order(&self) -> usize {
        if self.orders.contains(&3) { 3 } else { 2 }
    }
}

/// Rotary pair convention for the final tensor axis.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RopeLayout {
    /// Pair channels `(2i, 2i + 1)`.
    Adjacent,
    /// Pair channels `(i, i + d_head / 2)`.
    SplitHalf,
}

/// Materialised tensor dimensions.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ShapeConfig {
    /// Number of token IDs and output logits per position.
    pub vocab_size: usize,
    /// Residual stream width.
    pub d_model: usize,
    /// Number of unique blocks, not logical applications.
    pub n_layers: u32,
    /// Query head count.
    pub n_q_heads: usize,
    /// Shared key/value head count.
    pub n_kv_heads: usize,
    /// Width of each query, key and value head.
    pub d_head: usize,
    /// Maximum sequence length in tokens.
    pub context_length: usize,
    /// Feed-forward topology.
    pub mlp: MlpConfig,
    /// Attention and rotary options.
    pub attention: AttentionConfig,
}

/// Resolved feed-forward options.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct MlpConfig {
    /// Activation and matrix topology.
    pub activation: Activation,
    /// Internal width for the selected topology.
    pub hidden: usize,
}

/// Resolved attention options.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct AttentionConfig {
    /// Rotary frequency base.
    pub rope_base: f64,
    /// Pairing convention.
    pub rope_layout: RopeLayout,
    /// Whether Q and K have independent, learned per-dimension RMS scales.
    pub qk_norm: bool,
}

/// Resolved RMS normalisation options.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct NormConfig {
    /// Positive regulariser inside the square root.
    pub epsilon: f64,
}

/// Resolved embedding options.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct EmbeddingsConfig {
    /// Use the input table as the output weight.
    pub tied: bool,
}

/// Prelude injection into later core iterations.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Injection {
    /// Feed the previous state unchanged into the core.
    None,
    /// Add `alpha * prelude` before every core application except the first.
    Reinject,
}

/// Sampling distribution for variable training depth.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LoopDistribution {
    /// Uniform over the inclusive interval.
    Uniform,
}

/// Bounded variable training recurrence.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct VariableLoops {
    /// Minimum sampled recurrence count.
    pub min: u32,
    /// Maximum sampled recurrence count.
    pub max: u32,
    /// Distribution over the range.
    pub distribution: LoopDistribution,
}

/// Training recurrence policy, separate from the runtime inference count.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum TrainingLoops {
    /// Apply the core this many times to every batch.
    Fixed {
        /// Fixed number of core applications.
        train_loops: u32,
    },
    /// Sample a count for each batch using the caller's saved RNG.
    Variable {
        /// Inclusive depth range and distribution.
        variable_loops: VariableLoops,
    },
}

/// Resolved recurrence options.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct LoopConfig {
    /// Unique blocks preceding the shared core.
    pub prelude_layers: u32,
    /// Unique blocks reapplied each iteration.
    pub core_layers: u32,
    /// Unique blocks following the shared core.
    pub coda_layers: u32,
    /// Hard runtime recurrence limit.
    pub max_inference_loops: u32,
    /// Whether later iterations receive their original prelude input.
    pub injection: Injection,
    /// Initial mixing coefficient, zero when injection is disabled.
    pub injection_alpha: f64,
    /// Train the mixing coefficient instead of keeping it constant.
    pub injection_learned: bool,
    #[serde(flatten)]
    training_loops: TrainingLoops,
}

impl LoopConfig {
    /// The validated exclusive training recurrence policy.
    pub fn training_loops(&self) -> TrainingLoops {
        self.training_loops
    }

    /// Draw a training count from the caller's RNG. Fixed depth consumes no
    /// randomness; replay requires restoring the same RNG state.
    pub fn sample_train_loops(&self, rng: &mut impl Rng) -> u32 {
        match self.training_loops {
            TrainingLoops::Fixed { train_loops } => train_loops,
            TrainingLoops::Variable { variable_loops } => match variable_loops.distribution {
                LoopDistribution::Uniform => {
                    rng.random_range(variable_loops.min..=variable_loops.max)
                }
            },
        }
    }
}

/// An immutable, validated architecture. The legacy wire form omits RMS
/// `pre_norm`, `standard` residual, and disabled n-gram memory.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(try_from = "RawConfig")]
pub struct ModelConfig {
    schema_version: u32,
    family: Family,
    #[serde(skip_serializing_if = "PreNorm::is_rms")]
    pre_norm: PreNorm,
    #[serde(skip_serializing_if = "Residual::is_standard")]
    residual: Residual,
    #[serde(skip_serializing_if = "Option::is_none")]
    branches: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gate_rank: Option<usize>,
    #[serde(skip_serializing_if = "NgramMemory::is_off")]
    ngram_memory: NgramMemory,
    #[serde(skip_serializing_if = "Option::is_none")]
    ngram: Option<HashedNgramConfig>,
    shape: ShapeConfig,
    norm: NormConfig,
    embeddings: EmbeddingsConfig,
    #[serde(rename = "loop", skip_serializing_if = "Option::is_none")]
    recurrence: Option<LoopConfig>,
}

impl ModelConfig {
    /// Decode strict TOML, expand its optional profile and validate the result.
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        RawConfig::read(Fields::toml(toml::from_str(text)?))?.try_into()
    }

    /// Encode the materialised architecture without its preset name.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Decode strict JSON, expand its optional profile and validate the result.
    pub fn from_json_value(value: serde_json::Value) -> Result<Self, ConfigError> {
        RawConfig::read(Fields::from_value(FieldValue::Json(value), String::new())?)?.try_into()
    }

    /// SHA-256 of compact JSON with lexicographically sorted object keys.
    pub fn digest(&self) -> String {
        let mut value = serde_json::json!(self);
        value.sort_all_objects();
        hex::encode(Sha256::digest(value.to_string()))
    }

    /// Return the complete dense baseline configuration for a named preset.
    pub fn profile_preset(name: &str) -> Option<Self> {
        Some(Self::preset(Profile::from_name(name)?))
    }

    /// Return the complete dense baseline configuration for a preset.
    pub fn preset(profile: Profile) -> Self {
        let (vocab_size, d_model, n_layers, n_q_heads, n_kv_heads, d_head, hidden, context_length) =
            match profile {
                Profile::Micro => (512, 48, 2, 4, 2, 12, 128, 64),
                Profile::Tiny => (4096, 128, 4, 4, 2, 32, 512, 128),
                Profile::Small => (4096, 256, 4, 4, 2, 64, 1024, 256),
                Profile::Medium => (4096, 320, 6, 8, 2, 40, 1280, 384),
                Profile::Base => (4096, 384, 8, 6, 2, 64, 1536, 512),
            };
        Self {
            schema_version: 1,
            family: Family::Dense,
            pre_norm: PreNorm::Rms,
            residual: Residual::Standard,
            branches: None,
            gate_rank: None,
            ngram_memory: NgramMemory::Off,
            ngram: None,
            shape: ShapeConfig {
                vocab_size,
                d_model,
                n_layers,
                n_q_heads,
                n_kv_heads,
                d_head,
                context_length,
                mlp: MlpConfig {
                    activation: Activation::Relu2,
                    hidden,
                },
                attention: AttentionConfig {
                    rope_base: 10_000.0,
                    rope_layout: RopeLayout::Adjacent,
                    qk_norm: true,
                },
            },
            norm: NormConfig { epsilon: 1e-5 },
            embeddings: EmbeddingsConfig { tied: true },
            recurrence: None,
        }
    }

    /// Schema version of this configuration.
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }
    /// Selected model family.
    pub fn family(&self) -> Family {
        self.family
    }
    /// Resolved input normalisation shared by attention and the MLP.
    pub fn pre_norm(&self) -> PreNorm {
        self.pre_norm
    }
    /// Resolved residual update rule.
    pub fn residual(&self) -> Residual {
        self.residual
    }
    /// Number of widened residual branches, absent for standard residual.
    pub fn branches(&self) -> Option<usize> {
        self.branches
    }
    /// Elements per token in the residual state, including all branches.
    pub fn residual_width(&self) -> usize {
        self.shape.d_model * self.branches.unwrap_or(1)
    }
    /// Resolved bottleneck rank for GatedNorm or widened residual reads.
    pub fn gate_rank(&self) -> Option<usize> {
        self.gate_rank
    }
    /// Hashed memory settings, present only when explicitly enabled.
    pub fn ngram_memory(&self) -> Option<&HashedNgramConfig> {
        self.ngram.as_ref()
    }
    /// Resolved model dimensions and block options.
    pub fn shape(&self) -> &ShapeConfig {
        &self.shape
    }
    /// Resolved RMS normalisation options.
    pub fn norm(&self) -> &NormConfig {
        &self.norm
    }
    /// Resolved embedding options.
    pub fn embeddings(&self) -> &EmbeddingsConfig {
        &self.embeddings
    }
    /// Loop configuration, present only for the loop family.
    pub fn recurrence(&self) -> Option<&LoopConfig> {
        self.recurrence.as_ref()
    }
}

// Parse syntax once, then decode each typed leaf so a malformed value can report
// the complete field path even if its format only reports a local error.
enum FieldValue {
    Toml(toml::Value),
    Json(serde_json::Value),
}

enum FieldMap {
    Toml(toml::Table),
    Json(serde_json::Map<String, serde_json::Value>),
}

struct Fields {
    prefix: String,
    map: FieldMap,
}

fn schema_error(path: String, message: impl Into<String>) -> ConfigError {
    ConfigError::Schema {
        path: if path.is_empty() { "$".into() } else { path },
        message: message.into(),
    }
}

impl Fields {
    fn toml(map: toml::Table) -> Self {
        Self {
            prefix: String::new(),
            map: FieldMap::Toml(map),
        }
    }

    fn from_value(value: FieldValue, prefix: String) -> Result<Self, ConfigError> {
        let map = match value {
            FieldValue::Toml(toml::Value::Table(map)) => FieldMap::Toml(map),
            FieldValue::Json(serde_json::Value::Object(map)) => FieldMap::Json(map),
            _ => return Err(schema_error(prefix, "expected a table")),
        };
        Ok(Self { prefix, map })
    }

    fn path(&self, key: &str) -> String {
        if self.prefix.is_empty() {
            key.to_owned()
        } else {
            format!("{}.{key}", self.prefix)
        }
    }

    fn remove(&mut self, key: &str) -> Option<FieldValue> {
        match &mut self.map {
            FieldMap::Toml(map) => map.remove(key).map(FieldValue::Toml),
            FieldMap::Json(map) => map.shift_remove(key).map(FieldValue::Json),
        }
    }

    fn finish(&self) -> Result<(), ConfigError> {
        let unknown = match &self.map {
            FieldMap::Toml(map) => map.keys().next(),
            FieldMap::Json(map) => map.keys().next(),
        };
        if let Some(key) = unknown {
            return Err(schema_error(self.path(key), "unknown field"));
        }
        Ok(())
    }

    fn field<T: DeserializeOwned>(&self, key: &str, value: FieldValue) -> Result<T, ConfigError> {
        let parse_error =
            |error: &dyn std::fmt::Display| schema_error(self.path(key), error.to_string());
        match value {
            FieldValue::Toml(value) => value.try_into().map_err(|error| parse_error(&error)),
            FieldValue::Json(value) => {
                serde_json::from_value(value).map_err(|error| parse_error(&error))
            }
        }
    }

    fn required<T: DeserializeOwned>(&mut self, key: &str) -> Result<T, ConfigError> {
        let value = self
            .remove(key)
            .ok_or_else(|| schema_error(self.path(key), "missing required field"))?;
        self.field(key, value)
    }

    fn optional<T: DeserializeOwned>(&mut self, key: &str) -> Result<Option<T>, ConfigError> {
        match self.remove(key) {
            None | Some(FieldValue::Json(serde_json::Value::Null)) => Ok(None),
            Some(value) => self.field(key, value).map(Some),
        }
    }

    fn defaulted<T: DeserializeOwned + Default>(&mut self, key: &str) -> Result<T, ConfigError> {
        match self.remove(key) {
            Some(value) => self.field(key, value),
            None => Ok(T::default()),
        }
    }

    fn optional_section<T: Section>(&mut self, key: &str) -> Result<Option<T>, ConfigError> {
        match self.remove(key) {
            None | Some(FieldValue::Json(serde_json::Value::Null)) => Ok(None),
            Some(value) => T::read(Self::from_value(value, self.path(key))?).map(Some),
        }
    }

    fn defaulted_section<T: Section + Default>(&mut self, key: &str) -> Result<T, ConfigError> {
        match self.remove(key) {
            Some(value) => T::read(Self::from_value(value, self.path(key))?),
            None => Ok(T::default()),
        }
    }
}

trait Section: Sized {
    fn read(fields: Fields) -> Result<Self, ConfigError>;
}

// Keep named fields and their path-aware decoder together. The same schema is
// used by ordinary Serde consumers that deserialize a ModelConfig directly.
macro_rules! section {
    ($(#[$attr:meta])* $name:ident {
        $($(#[$field_attr:meta])* $read:ident $field:ident $(as $key:literal)? : $ty:ty),* $(,)?
    }) => {
        $(#[$attr])*
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct $name { $($(#[$field_attr])* $field: $ty),* }

        impl Section for $name {
            fn read(mut fields: Fields) -> Result<Self, ConfigError> {
                let result = Self { $($field: fields.$read(section!(@key $field $($key)?))?),* };
                fields.finish()?;
                Ok(result)
            }
        }
    };
    (@key $field:ident $key:literal) => { $key };
    (@key $field:ident) => { stringify!($field) };
}

section! {
    RawConfig {
        required schema_version: u32,
        required family: Family,
        optional profile: Option<Profile>,
        optional pre_norm: Option<PreNorm>,
        optional residual: Option<Residual>,
        optional branches: Option<usize>,
        optional gate_rank: Option<usize>,
        optional ngram_memory: Option<NgramMemory>,
        optional_section ngram: Option<RawNgram>,
        #[serde(default)]
        defaulted_section shape: RawShape,
        #[serde(default)]
        defaulted_section norm: RawNorm,
        #[serde(default)]
        defaulted_section embeddings: RawEmbeddings,
        #[serde(rename = "loop")]
        optional_section recurrence as "loop": Option<RawLoop>,
    }
}

section! {
    #[derive(Default)]
    RawNgram {
        optional orders: Option<Vec<u8>>,
        optional buckets: Option<Vec<u32>>,
        optional width: Option<usize>,
        optional hash_algorithm: Option<NgramHash>,
        optional hash_version: Option<u32>,
        optional seed: Option<u64>,
        optional injection: Option<NgramInjection>,
        optional injection_version: Option<u32>,
    }
}

impl RawNgram {
    fn resolve(self, d_model: usize) -> Result<HashedNgramConfig, ConfigError> {
        let orders = self.orders.unwrap_or_else(|| vec![2, 3]);
        if !matches!(orders.as_slice(), [2] | [3] | [2, 3]) {
            return Err(invalid("ngram.orders", "must be [2], [3], or [2, 3]"));
        }
        let buckets = self.buckets.unwrap_or_else(|| vec![4096; orders.len()]);
        if buckets.len() != orders.len()
            || buckets
                .iter()
                .any(|&count| !(1..=i32::MAX as u32).contains(&count))
        {
            return Err(invalid(
                "ngram.buckets",
                "must have one count in 1..=i32::MAX per enabled order",
            ));
        }
        let width = self.width.unwrap_or(64);
        if width == 0
            || orders
                .len()
                .checked_mul(width)
                .and_then(|n| n.checked_mul(d_model))
                .is_none()
            || buckets
                .iter()
                .any(|&count| (count as usize + 1).checked_mul(width).is_none())
        {
            return Err(invalid(
                "ngram.width",
                "must be positive and fit table and projection dimensions",
            ));
        }
        let hash_version = self.hash_version.unwrap_or(1);
        if hash_version != 1 {
            return Err(invalid("ngram.hash_version", "only version 1 is supported"));
        }
        let injection_version = self.injection_version.unwrap_or(1);
        if injection_version != 1 {
            return Err(invalid(
                "ngram.injection_version",
                "only version 1 is supported",
            ));
        }
        Ok(HashedNgramConfig {
            orders,
            buckets,
            width,
            hash_algorithm: self.hash_algorithm.unwrap_or_default(),
            hash_version,
            seed: self.seed.unwrap_or_default(),
            injection: self.injection.unwrap_or_default(),
            injection_version,
        })
    }
}

section! {
    #[derive(Default)]
    RawShape {
        optional vocab_size: Option<usize>,
        optional d_model: Option<usize>,
        optional n_layers: Option<u32>,
        optional n_q_heads: Option<usize>,
        optional n_kv_heads: Option<usize>,
        optional d_head: Option<usize>,
        optional context_length: Option<usize>,
        #[serde(default)]
        defaulted_section mlp: RawMlp,
        #[serde(default)]
        defaulted_section attention: RawAttention,
    }
}

section! {
    #[derive(Default)]
    RawMlp {
        optional activation: Option<Activation>,
        optional hidden: Option<usize>,
    }
}

section! {
    #[derive(Default)]
    RawAttention {
        optional rope_base: Option<f64>,
        optional rope_layout: Option<RopeLayout>,
        optional qk_norm: Option<bool>,
    }
}

section! {
    #[derive(Default)]
    RawNorm { optional epsilon: Option<f64> }
}

section! {
    #[derive(Default)]
    RawEmbeddings { optional tied: Option<bool> }
}

section! {
    RawLoop {
        required prelude_layers: u32,
        required core_layers: u32,
        required coda_layers: u32,
        required max_inference_loops: u32,
        required injection: Injection,
        optional injection_alpha: Option<f64>,
        #[serde(default)]
        defaulted injection_learned: bool,
        optional train_loops: Option<u32>,
        optional_section variable_loops: Option<VariableLoops>,
    }
}

impl Section for VariableLoops {
    fn read(mut fields: Fields) -> Result<Self, ConfigError> {
        let result = Self {
            min: fields.required("min")?,
            max: fields.required("max")?,
            distribution: fields.required("distribution")?,
        };
        fields.finish()?;
        Ok(result)
    }
}

impl RawLoop {
    fn resolve(self) -> Result<(LoopConfig, u32), ConfigError> {
        for (path, value) in [
            ("loop.prelude_layers", self.prelude_layers),
            ("loop.core_layers", self.core_layers),
            ("loop.coda_layers", self.coda_layers),
        ] {
            if value == 0 {
                return Err(invalid(path, "must be positive"));
            }
        }
        if !(1..=64).contains(&self.max_inference_loops) {
            return Err(invalid("loop.max_inference_loops", "must be in 1..=64"));
        }
        let training_loops = match (self.train_loops, self.variable_loops) {
            (Some(n), None) if (1..=self.max_inference_loops).contains(&n) => {
                TrainingLoops::Fixed { train_loops: n }
            }
            (Some(_), None) => {
                return Err(invalid(
                    "loop.train_loops",
                    "must be in 1..=max_inference_loops",
                ));
            }
            (None, Some(v)) => {
                if v.min == 0 || v.min > v.max {
                    return Err(invalid("loop.variable_loops.min", "must be in 1..=max"));
                }
                if v.max > self.max_inference_loops {
                    return Err(invalid(
                        "loop.variable_loops.max",
                        "must not exceed max_inference_loops",
                    ));
                }
                TrainingLoops::Variable { variable_loops: v }
            }
            _ => {
                return Err(invalid(
                    "loop",
                    "specify exactly one of train_loops and variable_loops",
                ));
            }
        };
        if self.injection_learned && self.injection != Injection::Reinject {
            return Err(invalid("loop.injection_learned", "requires reinject"));
        }
        if self.injection == Injection::Reinject && self.injection_alpha.is_none() {
            return Err(invalid("loop.injection_alpha", "required for reinject"));
        }
        let alpha = self.injection_alpha.unwrap_or(0.0);
        if !(0.0..=10.0).contains(&alpha) {
            return Err(invalid(
                "loop.injection_alpha",
                "must be finite and in 0..=10",
            ));
        }
        let depth = |loops| {
            self.core_layers
                .checked_mul(loops)
                .and_then(|core| core.checked_add(self.prelude_layers))
                .and_then(|depth| depth.checked_add(self.coda_layers))
        };
        let Some(unique) = depth(1) else {
            return Err(invalid("loop", "unique layer count overflows u32"));
        };
        if depth(self.max_inference_loops).is_none() {
            return Err(invalid("loop", "maximum logical depth overflows u32"));
        }
        Ok((
            LoopConfig {
                prelude_layers: self.prelude_layers,
                core_layers: self.core_layers,
                coda_layers: self.coda_layers,
                max_inference_loops: self.max_inference_loops,
                injection: self.injection,
                injection_alpha: if self.injection == Injection::None || alpha == 0.0 {
                    0.0
                } else {
                    alpha
                },
                injection_learned: self.injection_learned,
                training_loops,
            },
            unique,
        ))
    }
}

impl TryFrom<RawConfig> for ModelConfig {
    type Error = ConfigError;

    fn try_from(raw: RawConfig) -> Result<Self, Self::Error> {
        if raw.schema_version != 1 {
            return Err(invalid("schema_version", "must equal 1"));
        }
        let qwen = raw.family == Family::QwenCompatible;
        let preset = raw.profile.map(Self::preset);
        let fallback = preset.as_ref().map(Self::shape);
        let required = |value: Option<usize>, path| {
            value.ok_or_else(|| invalid(path, "requires an explicit value or a profile"))
        };
        let (recurrence, n_layers) = match (raw.family, raw.recurrence) {
            (Family::Loop, Some(loop_raw)) => {
                let (cfg, unique) = loop_raw.resolve()?;
                if raw.shape.n_layers.is_some_and(|v| v != unique) {
                    return Err(invalid(
                        "shape.n_layers",
                        "must equal prelude_layers + core_layers + coda_layers",
                    ));
                }
                (Some(cfg), unique)
            }
            (Family::Loop, None) => return Err(invalid("loop", "required for the loop family")),
            (_, Some(_)) => return Err(invalid("loop", "forbidden outside the loop family")),
            (_, None) => (
                None,
                raw.shape
                    .n_layers
                    .or_else(|| fallback.map(|s| s.n_layers))
                    .ok_or_else(|| {
                        invalid("shape.n_layers", "requires an explicit value or a profile")
                    })?,
            ),
        };
        let shape = ShapeConfig {
            vocab_size: required(
                raw.shape
                    .vocab_size
                    .or_else(|| fallback.map(|s| s.vocab_size)),
                "shape.vocab_size",
            )?,
            d_model: required(
                raw.shape.d_model.or_else(|| fallback.map(|s| s.d_model)),
                "shape.d_model",
            )?,
            n_layers,
            n_q_heads: required(
                raw.shape
                    .n_q_heads
                    .or_else(|| fallback.map(|s| s.n_q_heads)),
                "shape.n_q_heads",
            )?,
            n_kv_heads: required(
                raw.shape
                    .n_kv_heads
                    .or_else(|| fallback.map(|s| s.n_kv_heads)),
                "shape.n_kv_heads",
            )?,
            d_head: required(
                raw.shape.d_head.or_else(|| fallback.map(|s| s.d_head)),
                "shape.d_head",
            )?,
            context_length: required(
                raw.shape
                    .context_length
                    .or_else(|| fallback.map(|s| s.context_length)),
                "shape.context_length",
            )?,
            mlp: MlpConfig {
                activation: raw.shape.mlp.activation.unwrap_or(if qwen {
                    Activation::Swiglu
                } else {
                    Activation::Relu2
                }),
                hidden: required(
                    raw.shape
                        .mlp
                        .hidden
                        .or_else(|| fallback.map(|s| s.mlp.hidden)),
                    "shape.mlp.hidden",
                )?,
            },
            attention: AttentionConfig {
                rope_base: raw.shape.attention.rope_base.unwrap_or(if qwen {
                    1_000_000.0
                } else {
                    10_000.0
                }),
                rope_layout: raw.shape.attention.rope_layout.unwrap_or(if qwen {
                    RopeLayout::SplitHalf
                } else {
                    RopeLayout::Adjacent
                }),
                qk_norm: raw.shape.attention.qk_norm.unwrap_or(true),
            },
        };
        let norm = NormConfig {
            epsilon: raw.norm.epsilon.unwrap_or(if qwen { 1e-6 } else { 1e-5 }),
        };
        for (ok, path, message) in [
            (
                (258..=i32::MAX as usize).contains(&shape.vocab_size),
                "shape.vocab_size",
                "must be in 258..=i32::MAX",
            ),
            (
                shape.d_head >= 2 && shape.d_head.is_multiple_of(2),
                "shape.d_head",
                "must be even and at least two",
            ),
            (shape.n_q_heads > 0, "shape.n_q_heads", "must be positive"),
            (
                shape.n_kv_heads > 0 && shape.n_q_heads.is_multiple_of(shape.n_kv_heads),
                "shape.n_kv_heads",
                "must be positive and divide n_q_heads",
            ),
            (
                shape.n_q_heads.checked_mul(shape.d_head) == Some(shape.d_model),
                "shape.d_model",
                "must equal n_q_heads * d_head",
            ),
            (shape.n_layers > 0, "shape.n_layers", "must be positive"),
            (
                (1..=65_536).contains(&shape.context_length),
                "shape.context_length",
                "must be in 1..=65536",
            ),
            (shape.mlp.hidden > 0, "shape.mlp.hidden", "must be positive"),
            (
                shape.attention.rope_base.is_finite() && shape.attention.rope_base > 1.0,
                "shape.attention.rope_base",
                "must be finite and greater than one",
            ),
            (
                (norm.epsilon as f32).is_finite() && (norm.epsilon as f32) > 0.0,
                "norm.epsilon",
                "must be finite and positive in F32",
            ),
            (
                !qwen || shape.mlp.activation == Activation::Swiglu,
                "shape.mlp.activation",
                "qwen-compatible requires swiglu",
            ),
            (
                !qwen || shape.attention.rope_layout == RopeLayout::SplitHalf,
                "shape.attention.rope_layout",
                "qwen-compatible requires split_half",
            ),
            (
                !qwen || shape.attention.qk_norm,
                "shape.attention.qk_norm",
                "qwen-compatible requires QK normalisation",
            ),
            (
                [shape.d_model, shape.vocab_size, shape.mlp.hidden]
                    .iter()
                    .all(|&dim| dim.checked_mul(shape.d_model).is_some()),
                "shape",
                "parameter matrix size overflows usize",
            ),
        ] {
            if !ok {
                return Err(invalid(path, message));
            }
        }
        let pre_norm = raw.pre_norm.unwrap_or_default();
        let residual = raw.residual.unwrap_or_default();
        if qwen && residual == Residual::GatedBranches {
            return Err(invalid("residual", "qwen-compatible requires standard"));
        }
        if qwen && pre_norm == PreNorm::Gated {
            return Err(invalid("pre_norm", "qwen-compatible requires rms"));
        }
        let (branches, gate_width) = match (residual, raw.branches) {
            (Residual::Standard, None) => (None, shape.d_model),
            (Residual::Standard, Some(_)) => {
                return Err(invalid("branches", "requires residual = gated_branches"));
            }
            (Residual::GatedBranches, Some(k @ (2 | 4))) => {
                if pre_norm == PreNorm::Gated {
                    return Err(invalid(
                        "pre_norm",
                        "gated_branches replaces pre-normalisation; use rms",
                    ));
                }
                if recurrence.as_ref().is_some_and(|r| r.injection_learned) {
                    return Err(invalid(
                        "loop.injection_learned",
                        "gated_branches supports fixed reinjection only",
                    ));
                }
                let width = shape
                    .d_model
                    .checked_mul(k)
                    .filter(|width| width.checked_mul(k).is_some())
                    .ok_or_else(|| invalid("branches", "parameter matrix size overflows usize"))?;
                (Some(k), width)
            }
            (Residual::GatedBranches, _) => {
                return Err(invalid(
                    "branches",
                    "gated_branches requires 2 or 4 branches",
                ));
            }
        };
        let gate_rank = if pre_norm == PreNorm::Gated || branches.is_some() {
            let rank = raw.gate_rank.unwrap_or_else(|| (shape.d_model / 8).max(1));
            if rank == 0 {
                return Err(invalid("gate_rank", "must be positive"));
            }
            if rank.checked_mul(gate_width).is_none() {
                return Err(invalid(
                    "gate_rank",
                    "parameter matrix size overflows usize",
                ));
            }
            Some(rank)
        } else {
            if raw.gate_rank.is_some() {
                return Err(invalid(
                    "gate_rank",
                    "requires pre_norm = gated or residual = gated_branches",
                ));
            }
            None
        };
        let ngram_memory = raw.ngram_memory.unwrap_or_default();
        let ngram = match (ngram_memory, raw.ngram) {
            (NgramMemory::Off, None) => None,
            (NgramMemory::Off, Some(_)) => {
                return Err(invalid("ngram", "requires ngram_memory = hashed"));
            }
            (NgramMemory::Hashed, _) if qwen => {
                return Err(invalid("ngram_memory", "qwen-compatible requires off"));
            }
            (NgramMemory::Hashed, settings) => {
                Some(settings.unwrap_or_default().resolve(shape.d_model)?)
            }
        };
        Ok(Self {
            schema_version: 1,
            family: raw.family,
            pre_norm,
            residual,
            branches,
            gate_rank,
            ngram_memory,
            ngram,
            shape,
            norm,
            embeddings: EmbeddingsConfig {
                tied: raw.embeddings.tied.unwrap_or(true),
            },
            recurrence,
        })
    }
}
