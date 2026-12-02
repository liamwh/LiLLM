//! Burn decoder modules, forward execution, inspection and cached inference.

mod attention;
mod block;
mod gated_norm;
mod gated_residual;
pub mod kv;
pub mod lora;
mod mlp;
mod ngram;
mod precision;
mod rms_norm;
mod rope;

use std::{collections::HashSet, sync::Arc};

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::{DType, TensorData};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::Serialize;
use thiserror::Error;

use crate::config::{ConfigError, Injection, ModelConfig};
use crate::ngram::History;
use crate::registry::{count_unique_parameters, logical_depth};
use crate::units::ParamCount;

use self::attention::causal_mask;
use self::block::{BlockInput, BlockOutput, SublayerGateSample, TransformerBlock};
use self::lora::{LoraAdapters, LoraError};
use self::mlp::linear_with_precision;
use self::ngram::{NgramInput, NgramLayer};
use self::precision::MatmulPrecision;
use self::rms_norm::rms_norm;
use self::rope::RopeAngles;

pub use gated_norm::{GateSummary, LayerGateSummary};
pub use gated_residual::{BranchGateSummary, LayerResidualGateSummary};
pub use kv::{CacheKey, KvCache, KvCacheError, LayerPhase};

/// Gaussian scale for non-embedding matrices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixStd {
    /// Standard deviation `1/sqrt(fan_in)`.
    #[default]
    FanInHalf,
}

/// Initial scale on residual output matrices, not a forward multiplier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidualScale {
    /// Scale attention output and FFN down by `1/sqrt(2*logical_depth)`.
    #[default]
    DepthAware,
    /// No extra scaling.
    None,
}

/// Reproducible, fixed-order normal initialization [R03].
#[derive(Clone, Copy, Debug)]
pub struct InitConfig {
    /// Seed for the ChaCha20 parameter stream and Burn device RNG.
    pub seed: u64,
    /// Standard deviation of the embedding and untied logits matrices.
    pub embedding_std: f64,
    /// Initial standard deviation for the other matrices.
    pub matrix_std: MatrixStd,
    /// Additional scale on initial residual output projections.
    pub residual_output_scale: ResidualScale,
}

impl Default for InitConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            embedding_std: 0.02,
            matrix_std: MatrixStd::FanInHalf,
            residual_output_scale: ResidualScale::DepthAware,
        }
    }
}

/// Gaussian draws in a single fixed ChaCha20 stream, staged in F32 and stored
/// in the device's default float dtype.
fn normal_param(
    rng: &mut ChaCha20Rng,
    dims: [usize; 2],
    std: f64,
    device: &Device,
) -> Param<Tensor<2>> {
    normal_param_with_zero_prefix(rng, dims, std, device, 0)
}

fn normal_param_with_zero_prefix(
    rng: &mut ChaCha20Rng,
    dims: [usize; 2],
    std: f64,
    device: &Device,
    zero_prefix: usize,
) -> Param<Tensor<2>> {
    let std = std as f32;
    let weights = (0..zero_prefix)
        .map(|_| 0.0)
        .chain((zero_prefix..dims[0] * dims[1]).map(|_| {
            let standard: f32 = StandardNormal.sample(rng);
            standard * std
        }))
        .collect();
    Param::from_tensor(Tensor::from_data(TensorData::new(weights, dims), device))
}

/// Checked architecture, construction or forward input failure.
#[derive(Debug, Error)]
pub enum ModelError {
    /// Model layout cannot be represented.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The embedding scale is not positive and representable in F32.
    #[error("embedding_std must be finite and positive in F32")]
    EmbeddingStd,
    /// A loop count is missing, not allowed, zero or above the configured bound.
    #[error(
        "loop_count is required only for the loop family and must be in 1..=max_inference_loops"
    )]
    LoopCount,
    /// Forward tensor dimensions do not follow the contract.
    #[error("expected nonempty token/position tensors [B,T] and a matching attention mask")]
    Shape,
    /// A tensor is not on the same device as the weights.
    #[error("input tensors and model must share a device")]
    Device,
    /// A token ID is outside the vocabulary, or a position is negative.
    #[error("token ID or position ID is outside the supported range")]
    Index,
    /// N-gram token, position or mask metadata could not be transferred.
    #[error("could not read causal n-gram metadata")]
    NgramMetadata,
    /// Attention/hidden capture cannot retain a training graph.
    #[error("layer capture requires a non-autodiff model (call valid())")]
    CaptureAutodiff,
    /// Requested a nonexistent block occurrence or requested the same occurrence twice.
    #[error("invalid or repeated logical layer: {0:?}")]
    CaptureLayer(LogicalLayer),
    /// A sampled gate or its activation is nonfinite, or could not be read as F32.
    #[error("invalid gate diagnostics; expected finite FP32 samples")]
    GateDiagnostics,
    /// BF16 reference is limited to small, ordinary dense full-prefix forwards.
    #[error(
        "BF16 reference requires a dense RMSNorm model without gated residual or n-gram memory (width ≤64, FFN ≤256, blocks ≤4, vocabulary ≤1024, batch ≤2, prefix ≤8)"
    )]
    Bf16ReferenceBounds,
    /// The reference requires actual Burn BF16 conversion on this device.
    #[error("device does not support Burn BF16")]
    Bf16ReferenceDevice,
    /// No implicit cast of stored model weights is allowed.
    #[error("BF16 reference requires FP32 master parameters")]
    Bf16ReferenceMaster,
    /// Invalid cache construction or reuse.
    #[error(transparent)]
    Cache(#[from] KvCacheError),
}

/// Tensors for a full-prefix forward pass.
#[derive(Clone, Debug)]
pub struct ForwardInput {
    /// Vocabulary IDs `[B,T]`.
    pub token_ids: Tensor<2, Int>,
    /// Nonnegative rotary positions `[B,T]`, which may reset between segments.
    pub position_ids: Tensor<2, Int>,
    /// With hashed memory, the diagonal marks valid queries and the nearest
    /// preceding entries mark same-segment access. A position discontinuity
    /// starts fresh even if the mask allows access to earlier keys.
    /// True permits attention `[B,1,T,T]`; causality is enforced independently.
    pub attention_mask: Tensor<4, Bool>,
    /// Required runtime count for Loop; absent for the two dense families.
    pub loop_count: Option<u32>,
}

/// Result of a full-prefix forward pass.
#[derive(Debug)]
pub struct ForwardOutput {
    /// Vocabulary scores `[B,T,V]` (not probabilities).
    pub logits: Tensor<3>,
    /// Present only when recurrence diagnostics were requested.
    pub loop_deltas: Vec<LoopDelta>,
    /// Captured layers in execution order, if requested.
    pub captures: Vec<LayerCapture>,
    /// Bounded GatedNorm summaries in execution order; empty for RMS or ordinary forwards.
    pub gate_summaries: Vec<LayerGateSummary>,
    /// Bounded per-branch read/write statistics, empty without capture or diagnostics.
    pub residual_gate_summaries: Vec<LayerResidualGateSummary>,
}

/// Whole-batch diagnostics for one core iteration, before coda. Widened
/// residuals are read out by taking the branch mean, as at the final head.
#[derive(Debug)]
pub struct LoopDelta {
    /// One-based iteration.
    pub iteration: u32,
    /// `||h_r-h_(r-1)|| / max(||h_(r-1)||, 1e-6)`.
    pub rel_l2_delta: Tensor<1>,
    /// Cosine similarity, zero if either state has zero norm.
    pub cosine: Tensor<1>,
}

/// Address of a block application (core repeats the same physical block ID).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct LogicalLayer {
    /// Zero-based index of the unique parameter-owning block.
    pub physical_block: usize,
    /// One-based core iteration, zero for non-core blocks.
    pub iteration: u32,
}

/// Select logical layers and data to retain during an inference pass.
#[derive(Clone, Debug, Default)]
pub struct CaptureRequest {
    /// Selected applications, without duplicates.
    pub layers: Vec<LogicalLayer>,
    /// Retain attention probabilities `[B,Hq,T,T]`.
    pub want_attention: bool,
    /// Retain the post-block hidden state `[B,T,D]`, averaged across branches if widened.
    pub want_hidden: bool,
}

/// Requested activations for one logical layer.
#[derive(Debug)]
pub struct LayerCapture {
    /// Logical address (as opposed to the parameter-owning block alone).
    pub layer: LogicalLayer,
    /// Selected layer's F32 attention probabilities, when requested.
    pub attention: Option<Tensor<4>>,
    /// Selected layer's post-block hidden state, when requested.
    pub hidden: Option<Tensor<3>>,
}

/// One unique parameter visited by Burn, including its optimizer identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamInfo {
    /// Stable dot-separated parameter path.
    pub path: String,
    /// Burn parameter ID.
    pub id: ParamId,
    /// Dimensions in storage order.
    pub shape: Vec<usize>,
    /// Tensor dtype.
    pub dtype: DType,
    /// Number of elements in the parameter.
    pub numel: ParamCount,
}

/// Bias-free decoder for Dense, Loop and Qwen-compatible configurations.
#[derive(Module, Debug)]
pub struct Model {
    token_embd: Param<Tensor<2>>,
    blocks: Vec<TransformerBlock>,
    final_norm: Param<Tensor<1>>,
    output: Option<Param<Tensor<2>>>,
    loop_injection_alpha: Option<Param<Tensor<1>>>,
    ngram: Option<NgramLayer>,
    #[module(skip)]
    cfg: Arc<ModelConfig>,
    #[module(skip)]
    architecture_digest: Arc<str>,
}

pub(super) fn resolve_loop_count(cfg: &ModelConfig, loops: Option<u32>) -> Result<u32, ModelError> {
    match (cfg.recurrence(), loops) {
        (None, None) => Ok(0),
        (Some(r), Some(n)) if (1..=r.max_inference_loops).contains(&n) => Ok(n),
        _ => Err(ModelError::LoopCount),
    }
}

impl Model {
    /// Initialise unique parameters in traversal order with a local ChaCha20
    /// stream, so another model or device RNG user cannot change these weights.
    /// Also seed the Burn device before constructing any tensors.
    pub fn new(cfg: &ModelConfig, init: &InitConfig, device: &Device) -> Result<Self, ModelError> {
        count_unique_parameters(cfg)?;
        let std = init.embedding_std as f32;
        if !std.is_finite() || std <= 0.0 {
            return Err(ModelError::EmbeddingStd);
        }
        let s = cfg.shape();
        let scale = match init.residual_output_scale {
            ResidualScale::DepthAware => (2.0 * f64::from(logical_depth(cfg))).sqrt().recip(),
            ResidualScale::None => 1.0,
        };
        device.seed(init.seed);
        let mut rng = ChaCha20Rng::seed_from_u64(init.seed);
        let token_embd = normal_param(
            &mut rng,
            [s.vocab_size, s.d_model],
            init.embedding_std,
            device,
        );
        let blocks = (0..s.n_layers)
            .map(|_| TransformerBlock::new(cfg, init, scale, device, &mut rng))
            .collect();
        let final_norm = Param::from_tensor(Tensor::ones([s.d_model], device));
        let output = (!cfg.embeddings().tied).then(|| {
            normal_param(
                &mut rng,
                [s.vocab_size, s.d_model],
                init.embedding_std,
                device,
            )
        });
        let loop_injection_alpha = cfg
            .recurrence()
            .filter(|r| r.injection_learned)
            .map(|r| Param::from_tensor(Tensor::full([1], r.injection_alpha, device)));
        let ngram = cfg
            .ngram_memory()
            .map(|memory| NgramLayer::new(memory, s.d_model, init, &mut rng, device));
        Ok(Self {
            token_embd,
            blocks,
            final_norm,
            output,
            loop_injection_alpha,
            ngram,
            cfg: Arc::new(cfg.clone()),
            architecture_digest: cfg.digest().into(),
        })
    }

    /// Device of the model's parameters.
    pub fn device(&self) -> Device {
        self.token_embd.val().device()
    }

    /// Materialised architecture used to build the model.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Distinct live parameters in Burn module traversal order.
    pub fn parameter_paths(&self) -> Vec<ParamInfo> {
        #[derive(Default)]
        struct Paths {
            path: String,
            params: Vec<ParamInfo>,
        }
        impl ModuleVisitor for Paths {
            fn enter_module(&mut self, name: &str, _: &str) {
                if !self.path.is_empty() {
                    self.path.push('.');
                }
                self.path.push_str(name);
            }
            fn exit_module(&mut self, _: &str, _: &str) {
                self.path.truncate(self.path.rfind('.').unwrap_or(0));
            }
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let value = param.val();
                let shape = value.dims().to_vec();
                self.params.push(ParamInfo {
                    path: self.path.clone(),
                    id: param.id,
                    numel: ParamCount::new(shape.iter().map(|&n| n as u64).product()),
                    shape,
                    dtype: value.dtype(),
                });
            }
        }
        let mut paths = Paths::default();
        self.visit(&mut paths);
        paths.params
    }

    /// Compute full-prefix logits with no capture or recurrence diagnostics.
    pub fn forward(&self, input: ForwardInput) -> Result<ForwardOutput, ModelError> {
        self.forward_full(input, None, false, None, MatmulPrecision::Standard)
    }

    /// Qualification reference for small, ordinary dense full-prefix models.
    /// Every dot product sees BF16-rounded operands widened to FP32 before
    /// multiplying. Activations, logits, reductions and master weights stay
    /// FP32. This tests the rounding policy, not native BF16 execution.
    pub fn forward_bf16_reference(&self, input: ForwardInput) -> Result<ForwardOutput, ModelError> {
        MatmulPrecision::check_bf16_reference(self, input.token_ids.dims())?;
        self.forward_full(input, None, false, None, MatmulPrecision::Bf16Reference)
    }

    /// Compute full-prefix logits with low-rank adapter projections. Callers
    /// training only an adapter should pass a frozen base (`Module::no_grad`).
    pub fn forward_with_lora(
        &self,
        input: ForwardInput,
        adapters: &LoraAdapters,
    ) -> Result<ForwardOutput, LoraError> {
        adapters.check(self)?;
        Ok(self.forward_full(
            input,
            None,
            false,
            Some(adapters),
            MatmulPrecision::Standard,
        )?)
    }

    /// Fold the low-rank updates into ordinary decoder weights. The returned
    /// record has the same parameter paths and tied aliases as the base.
    pub fn merge_lora(mut self, adapters: &LoraAdapters) -> Result<Self, LoraError> {
        adapters.check(&self)?;
        self.blocks = self
            .blocks
            .into_iter()
            .zip(&adapters.blocks)
            .map(|(block, update)| block.merge_lora(update))
            .collect();
        Ok(self)
    }

    /// Compute full-prefix logits, recurrence deltas and bounded gate summaries.
    pub fn forward_with_diagnostics(
        &self,
        input: ForwardInput,
    ) -> Result<ForwardOutput, ModelError> {
        self.forward_full(input, None, true, None, MatmulPrecision::Standard)
    }

    /// Capture selected logical layer activations and gate summaries on a
    /// non-autodiff model.
    pub fn forward_with_capture(
        &self,
        input: ForwardInput,
        request: &CaptureRequest,
    ) -> Result<ForwardOutput, ModelError> {
        if self.token_embd.val().device().is_autodiff() {
            return Err(ModelError::CaptureAutodiff);
        }
        self.forward_full(input, Some(request), false, None, MatmulPrecision::Standard)
    }

    /// Prefill or continue a cache whose earlier token and pad history is fixed.
    /// `pad_mask [B,T_total]` marks allowed keys in each independent batch row.
    pub fn forward_step(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        pad_mask: Tensor<2, Bool>,
        cache: &mut KvCache,
        loop_count: Option<u32>,
    ) -> Result<Tensor<3>, ModelError> {
        let [b, t] = tokens.dims();
        let total = self.check_cache(cache, b, t, loop_count)?;
        if pad_mask.dims() != [b, total] {
            return Err(ModelError::Shape);
        }
        self.step(
            tokens,
            positions,
            pad_mask.reshape([b, 1, 1, total]),
            cache,
            loop_count,
            total,
        )
    }

    /// Cached prefill/decode with an explicit `[B,1,T_new,T_total]` mask.
    /// Packed segments require this form. Earlier rows' mask semantics must not
    /// change mid-session; if they change, reset and replay the entire prefix.
    pub fn forward_step_with_mask(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        attention_mask: Tensor<4, Bool>,
        cache: &mut KvCache,
        loop_count: Option<u32>,
    ) -> Result<Tensor<3>, ModelError> {
        let [b, t] = tokens.dims();
        let total = self.check_cache(cache, b, t, loop_count)?;
        if attention_mask.dims() != [b, 1, t, total] {
            return Err(ModelError::Shape);
        }
        self.step(tokens, positions, attention_mask, cache, loop_count, total)
    }

    fn check_cache(
        &self,
        cache: &KvCache,
        batch: usize,
        new: usize,
        loops: Option<u32>,
    ) -> Result<usize, ModelError> {
        if new == 0 || batch == 0 {
            return Err(ModelError::Shape);
        }
        Ok(cache.check_append(
            &self.architecture_digest,
            self.token_embd.id,
            batch,
            new,
            loops,
            &self.token_embd.val().device(),
        )?)
    }

    fn step(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        mask: Tensor<4, Bool>,
        cache: &mut KvCache,
        loop_count: Option<u32>,
        total: usize,
    ) -> Result<Tensor<3>, ModelError> {
        let r = resolve_loop_count(&self.cfg, loop_count)?;
        self.check_inputs(&tokens, &positions, &mask)?;
        let x = self.embed_residual(tokens, &positions, &mask, cache.ngram_history())?;
        let angles = self.rotary(positions);
        let causal = causal_mask(mask, cache.cache_len(), total - cache.cache_len());
        let h = self.run(x, r, None, |index, layer, x| {
            let block = &self.blocks[layer.physical_block];
            block
                .forward(
                    x,
                    BlockInput {
                        cfg: &self.cfg,
                        angles: &angles,
                        mask: causal.clone(),
                        adapter: None,
                        precision: MatmulPrecision::Standard,
                        capture_attention: false,
                        capture_gates: false,
                    },
                    |k, v| cache.append(index, k, v, total),
                )
                .state
        });
        let logits = self.head(h, MatmulPrecision::Standard);
        cache.commit(total, self.token_embd.id);
        Ok(logits)
    }

    fn forward_full(
        &self,
        input: ForwardInput,
        request: Option<&CaptureRequest>,
        diagnostics: bool,
        adapters: Option<&LoraAdapters>,
        precision: MatmulPrecision,
    ) -> Result<ForwardOutput, ModelError> {
        let ForwardInput {
            token_ids,
            position_ids,
            attention_mask,
            loop_count,
        } = input;
        let r = resolve_loop_count(&self.cfg, loop_count)?;
        let [b, t] = token_ids.dims();
        if b == 0
            || t == 0
            || t > self.cfg.shape().context_length
            || attention_mask.dims() != [b, 1, t, t]
        {
            return Err(ModelError::Shape);
        }
        self.check_inputs(&token_ids, &position_ids, &attention_mask)?;
        let mut requested = HashSet::new();
        if let Some(request) = request {
            for &layer in &request.layers {
                if !self.valid_layer(layer, r) || !requested.insert(layer) {
                    return Err(ModelError::CaptureLayer(layer));
                }
            }
        }
        let x = self.embed_residual(token_ids, &position_ids, &attention_mask, &mut [])?;
        let angles = self.rotary(position_ids);
        let mask = causal_mask(attention_mask, 0, t);
        let mut captures = Vec::with_capacity(requested.len());
        let mut deltas = Vec::with_capacity(if diagnostics { r as usize } else { 0 });
        let mut gate_samples = Vec::new();
        let mut residual_samples = Vec::new();
        let y = self.run(
            x,
            r,
            diagnostics.then_some(&mut deltas),
            |_, layer, state| {
                let block = &self.blocks[layer.physical_block];
                let adapter = adapters.map(|adapters| &adapters.blocks[layer.physical_block]);
                let selected = request.filter(|_| requested.contains(&layer));
                let BlockOutput {
                    state,
                    attention,
                    attention_gate,
                    mlp_gate,
                } = block.forward(
                    state,
                    BlockInput {
                        cfg: &self.cfg,
                        angles: &angles,
                        mask: mask.clone(),
                        adapter,
                        precision,
                        capture_attention: selected.is_some_and(|r| r.want_attention),
                        capture_gates: diagnostics || selected.is_some(),
                    },
                    |k, v| (k, v),
                );
                match (attention_gate, mlp_gate) {
                    (Some(SublayerGateSample::Norm(a)), Some(SublayerGateSample::Norm(m))) => {
                        gate_samples.push((layer, *a, *m));
                    }
                    (
                        Some(SublayerGateSample::Residual(a)),
                        Some(SublayerGateSample::Residual(m)),
                    ) => {
                        residual_samples.push((layer, *a, *m));
                    }
                    _ => {}
                }
                if let Some(request) = selected {
                    captures.push(LayerCapture {
                        layer,
                        attention,
                        hidden: request
                            .want_hidden
                            .then(|| self.collapse_residual(state.clone())),
                    });
                }
                state
            },
        );
        Ok(ForwardOutput {
            logits: self.head(y, precision),
            loop_deltas: deltas,
            captures,
            gate_summaries: gated_norm::summarize(gate_samples)?,
            residual_gate_summaries: gated_residual::summarize(residual_samples)?,
        })
    }

    fn valid_layer(&self, layer: LogicalLayer, r: u32) -> bool {
        if layer.physical_block >= self.blocks.len() {
            return false;
        }
        let in_core = self.cfg.recurrence().is_some_and(|l| {
            (l.prelude_layers as usize..(l.prelude_layers + l.core_layers) as usize)
                .contains(&layer.physical_block)
        });
        if in_core {
            (1..=r).contains(&layer.iteration)
        } else {
            layer.iteration == 0
        }
    }

    fn check_inputs(
        &self,
        tokens: &Tensor<2, Int>,
        positions: &Tensor<2, Int>,
        mask: &Tensor<4, Bool>,
    ) -> Result<(), ModelError> {
        if positions.dims() != tokens.dims() {
            return Err(ModelError::Shape);
        }
        let device = self.token_embd.val().device();
        if tokens.device() != device || positions.device() != device || mask.device() != device {
            return Err(ModelError::Device);
        }
        // The hashed path checks indices in its metadata readback.
        if self.ngram.is_some() {
            return Ok(());
        }
        let invalid = tokens
            .clone()
            .lower_elem(0)
            .bool_or(
                tokens
                    .clone()
                    .greater_equal_elem(self.cfg.shape().vocab_size as i32),
            )
            .bool_or(positions.clone().lower_elem(0));
        // Burn select assumes valid indices. Read one validation scalar rather
        // than exposing a backend panic or quietly changing an invalid token.
        if invalid.any().into_scalar::<bool>() {
            return Err(ModelError::Index);
        }
        Ok(())
    }

    fn rotary(&self, positions: Tensor<2, Int>) -> RopeAngles {
        let s = self.cfg.shape();
        RopeAngles::new(positions, s.d_head, s.attention.rope_base)
    }

    fn embed(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [b, t] = tokens.dims();
        self.token_embd
            .val()
            .select(0, tokens.reshape([b * t]))
            .reshape([b, t, self.cfg.shape().d_model])
    }

    fn embed_residual(
        &self,
        tokens: Tensor<2, Int>,
        positions: &Tensor<2, Int>,
        mask: &Tensor<4, Bool>,
        history: &mut [History],
    ) -> Result<Tensor<3>, ModelError> {
        let memory = self
            .ngram
            .as_ref()
            .zip(self.cfg.ngram_memory())
            .map(|(layer, cfg)| {
                layer.project(
                    cfg,
                    NgramInput {
                        tokens: &tokens,
                        positions,
                        mask,
                        vocab_size: self.cfg.shape().vocab_size,
                    },
                    history,
                )
            })
            .transpose()?;
        let mut state = self.embed(tokens);
        if let Some(memory) = memory {
            state = state + memory;
        }
        Ok(match self.cfg.branches() {
            Some(k) => gated_residual::expand(state, k),
            None => state,
        })
    }

    fn collapse_residual(&self, state: Tensor<3>) -> Tensor<3> {
        match self.cfg.branches() {
            Some(k) => gated_residual::collapse(state, k),
            None => state,
        }
    }

    fn head(&self, state: Tensor<3>, precision: MatmulPrecision) -> Tensor<3> {
        let normed = rms_norm(
            self.collapse_residual(state),
            self.final_norm.val(),
            self.cfg.norm().epsilon,
        );
        linear_with_precision(
            normed,
            self.output.as_ref().unwrap_or(&self.token_embd),
            precision,
        )
    }

    /// Execute physical blocks in logical order, using the same parameters on
    /// every core iteration. Prelude is retained only if reinjection needs it.
    fn run(
        &self,
        mut h: Tensor<3>,
        r: u32,
        mut deltas: Option<&mut Vec<LoopDelta>>,
        mut apply: impl FnMut(usize, LogicalLayer, Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        let mut index = 0;
        let mut visit = |physical_block, iteration, state| {
            let out = apply(
                index,
                LogicalLayer {
                    physical_block,
                    iteration,
                },
                state,
            );
            index += 1;
            out
        };
        match self.cfg.recurrence() {
            None => {
                for i in 0..self.blocks.len() {
                    h = visit(i, 0, h);
                }
            }
            Some(l) => {
                let p = l.prelude_layers as usize;
                let core_end = p + l.core_layers as usize;
                for i in 0..p {
                    h = visit(i, 0, h);
                }
                let injected = (r > 1 && l.injection == Injection::Reinject).then(|| {
                    if let Some(alpha) = &self.loop_injection_alpha {
                        h.clone() * alpha.val().reshape([1, 1, 1])
                    } else {
                        h.clone().mul_scalar(l.injection_alpha)
                    }
                });
                for iteration in 1..=r {
                    let prev = deltas.as_ref().map(|_| h.clone());
                    if iteration > 1
                        && let Some(injected) = &injected
                    {
                        h = h + injected.clone();
                    }
                    for i in p..core_end {
                        h = visit(i, iteration, h);
                    }
                    if let (Some(prev), Some(deltas)) = (prev, deltas.as_deref_mut()) {
                        deltas.push(loop_delta(
                            iteration,
                            self.collapse_residual(prev.detach()),
                            self.collapse_residual(h.clone().detach()),
                        ));
                    }
                }
                for i in core_end..self.blocks.len() {
                    h = visit(i, 0, h);
                }
            }
        }
        h
    }
}

/// F32 diagnostics on detached representations.
fn loop_delta(iteration: u32, prev: Tensor<3>, next: Tensor<3>) -> LoopDelta {
    let prev = prev.cast(DType::F32);
    let next = next.cast(DType::F32);
    let prev_norm = prev.clone().square().sum().sqrt();
    let next_norm = next.clone().square().sum().sqrt();
    let denom = prev_norm.clone() * next_norm;
    let no_norm = denom.clone().equal_elem(0.0);
    LoopDelta {
        iteration,
        rel_l2_delta: (next.clone() - prev.clone()).square().sum().sqrt()
            / prev_norm.clamp_min(1e-6),
        cosine: ((next * prev).sum() / denom.mask_fill(no_norm.clone(), 1.0))
            .mask_fill(no_norm, 0.0),
    }
}

#[cfg(test)]
mod tests;
