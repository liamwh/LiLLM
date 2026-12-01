//! Architecture-only parameter layout and nominal compute accounting.

use crate::config::{Activation, ConfigError, ModelConfig, TrainingLoops, invalid};
use crate::units::ParamCount;

/// Role of a trainable tensor in the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// Input token table or output head.
    Embedding,
    /// Attention projection weight.
    AttentionMatrix,
    /// Feed-forward projection weight.
    MlpMatrix,
    /// GatedNorm or widened residual read/write projection.
    NormGateMatrix,
    /// RMSNorm multiplicative weight.
    NormScale,
    /// A learned scalar.
    Scalar,
}

/// Default hybrid optimizer group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimGroup {
    /// Embeddings, layer gains, norm and residual gate projections and scalars.
    AdamW,
    /// Attention and MLP matrices.
    Muon,
}

/// One distinct trainable tensor. Aliases do not allocate parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamSpec {
    /// Stable dot-separated path.
    pub name: String,
    /// Tensor dimensions; matrices are `[out, in]`.
    pub shape: Vec<usize>,
    /// Architectural role.
    pub kind: ParamKind,
    /// Default hybrid optimizer group.
    pub optimizer_group: OptimGroup,
    /// Number of scalar elements.
    pub count: ParamCount,
    /// Alternate names referring to this tensor.
    pub aliases: Vec<String>,
}

/// List the distinct live tensors without allocating a model.
///
/// Each ReLU² block has `2*d*d + 2*d*Hkv*Dh + 2*d*f` matrix elements;
/// SwiGLU adds `d*f`. Add `2*Dh` if QK-Norm is enabled. Each sublayer has
/// either `d` norm gains (plus `2*d*r` for GatedNorm) or `K*d` gains and
/// `2*K*d*r + K*K*d` gate weights for widened residual. Shared blocks appear
/// once irrespective of loop depth.
pub fn parameter_layout(cfg: &ModelConfig) -> Result<Vec<ParamSpec>, ConfigError> {
    use ParamKind::{AttentionMatrix, Embedding, MlpMatrix, NormGateMatrix, NormScale, Scalar};
    let s = cfg.shape();
    let d = s.d_model;
    let kv = s.n_kv_heads * s.d_head;
    let f = s.mlp.hidden;
    let gate_rank = cfg.gate_rank();
    let branches = cfg.branches();
    let width = cfg.residual_width();
    let mut layout = Vec::new();
    let mut add = |name: String, kind, shape: &[usize], alias: Option<&str>| {
        let count = shape
            .iter()
            .try_fold(1u64, |n, &a| n.checked_mul(a as u64))
            .ok_or_else(|| invalid("shape", "parameter tensor count overflows u64"))?;
        layout.push(ParamSpec {
            name,
            kind,
            shape: shape.to_vec(),
            count: ParamCount::new(count),
            optimizer_group: match kind {
                AttentionMatrix | MlpMatrix => OptimGroup::Muon,
                Embedding | NormScale | NormGateMatrix | Scalar => OptimGroup::AdamW,
            },
            aliases: alias.into_iter().map(str::to_owned).collect(),
        });
        Ok::<_, ConfigError>(())
    };
    add(
        "token_embd".into(),
        Embedding,
        &[s.vocab_size, d],
        cfg.embeddings().tied.then_some("output"),
    )?;
    for i in 0..s.n_layers {
        let mut block =
            |path, kind, shape: &[usize]| add(format!("blocks.{i}.{path}"), kind, shape, None);
        block("attn_norm", NormScale, &[width])?;
        block("attn_q", AttentionMatrix, &[d, d])?;
        block("attn_k", AttentionMatrix, &[kv, d])?;
        block("attn_v", AttentionMatrix, &[kv, d])?;
        block("attn_output", AttentionMatrix, &[d, d])?;
        if s.attention.qk_norm {
            block("attn_q_norm", NormScale, &[s.d_head])?;
            block("attn_k_norm", NormScale, &[s.d_head])?;
        }
        block("ffn_norm", NormScale, &[width])?;
        if s.mlp.activation == Activation::Swiglu {
            block("ffn_gate", MlpMatrix, &[f, d])?;
        }
        block("ffn_up", MlpMatrix, &[f, d])?;
        block("ffn_down", MlpMatrix, &[d, f])?;
        match (branches, gate_rank) {
            (Some(k), Some(r)) => {
                for (down, up, write) in [
                    (
                        "attn_residual_gate.read.down",
                        "attn_residual_gate.read.up",
                        "attn_residual_gate.write",
                    ),
                    (
                        "ffn_residual_gate.read.down",
                        "ffn_residual_gate.read.up",
                        "ffn_residual_gate.write",
                    ),
                ] {
                    block(down, NormGateMatrix, &[r, width])?;
                    block(up, NormGateMatrix, &[width, r])?;
                    block(write, NormGateMatrix, &[k, width])?;
                }
            }
            (None, Some(r)) => {
                block("attn_norm_gate.down", NormGateMatrix, &[r, d])?;
                block("attn_norm_gate.up", NormGateMatrix, &[d, r])?;
                block("ffn_norm_gate.down", NormGateMatrix, &[r, d])?;
                block("ffn_norm_gate.up", NormGateMatrix, &[d, r])?;
            }
            (_, None) => {}
        }
    }
    add("final_norm".into(), NormScale, &[d], None)?;
    if !cfg.embeddings().tied {
        add("output".into(), Embedding, &[s.vocab_size, d], None)?;
    }
    if cfg.recurrence().is_some_and(|r| r.injection_learned) {
        add("loop_injection_alpha".into(), Scalar, &[1], None)?;
    }
    Ok(layout)
}

/// Count the unique trainable elements, including norm scales and learned alpha.
pub fn count_unique_parameters(cfg: &ModelConfig) -> Result<ParamCount, ConfigError> {
    let s = cfg.shape();
    let d = s.d_model as u128;
    let kv = s.n_kv_heads as u128 * s.d_head as u128;
    let f = s.mlp.hidden as u128;
    let n_mlp = if s.mlp.activation == Activation::Relu2 {
        2
    } else {
        3
    };
    let width = cfg.residual_width() as u128;
    let branches = cfg.branches().unwrap_or(0) as u128;
    let gate = 2 * width * (2 * cfg.gate_rank().unwrap_or(0) as u128 + branches);
    let matrices = 2 * d * d + 2 * d * kv + n_mlp * d * f + gate;
    let norm = 2 * width
        + if s.attention.qk_norm {
            2 * s.d_head as u128
        } else {
            0
        };
    let block = matrices + norm;
    let embeddings = if cfg.embeddings().tied { 1 } else { 2 } * s.vocab_size as u128 * d;
    let alpha = u128::from(cfg.recurrence().is_some_and(|r| r.injection_learned));
    let total = block * u128::from(s.n_layers) + embeddings + d + alpha;
    u64::try_from(total)
        .map(ParamCount::new)
        .map_err(|_| invalid("shape", "unique parameter count overflows u64"))
}

/// Block applications at fixed training depth, or at the maximum sampled training depth.
pub fn logical_depth(cfg: &ModelConfig) -> u32 {
    match cfg.recurrence() {
        None => cfg.shape().n_layers,
        Some(r) => {
            let loops = match r.training_loops() {
                TrainingLoops::Fixed { train_loops } => train_loops,
                TrainingLoops::Variable { variable_loops } => variable_loops.max,
            };
            r.prelude_layers + loops * r.core_layers + r.coda_layers
        }
    }
}

/// Nominal training FLOP estimate, not a measurement of backend kernel work.
#[derive(Clone, Debug, PartialEq)]
pub struct FlopsEstimate {
    /// Linear projection FLOPs, including the vocabulary projection.
    pub matmul: f64,
    /// Attention score and value-products FLOPs.
    pub attention: f64,
    /// Sequence-length, depth and operation-count conventions.
    pub assumptions: String,
}

/// Training FLOPs at the configured context and maximum configured training depth.
pub fn flops_estimate(cfg: &ModelConfig, tokens: u64) -> FlopsEstimate {
    let positions = cfg.shape().context_length;
    let depth = logical_depth(cfg);
    let (matmul, attention) = training_flops(cfg, tokens, positions, depth);
    FlopsEstimate {
        matmul,
        attention,
        assumptions: format!(
            "Training estimate (forward + backward), context {positions}, logical depth {depth} (maximum for variable training); square attention, ignores lookup, norms, activations and masking overhead"
        ),
    }
}

/// Estimate `(projection FLOPs, attention FLOPs)` for executed packed positions.
///
/// Forward and backward cost six FLOPs per multiply-accumulate, covering the
/// forward product and two reverse products. The QK and AV products each cost
/// `6 * tokens * positions * n_q_heads * d_head * depth`. `tokens` includes
/// padding and `depth` counts logical applications, not unique blocks. The
/// vocabulary projection is included even when its weights are tied. Masks,
/// embedding lookup, pointwise operators, norms and optimiser work aren't
/// counted as skipped or included in the projection estimate.
pub fn training_flops(cfg: &ModelConfig, tokens: u64, positions: usize, depth: u32) -> (f64, f64) {
    let s = cfg.shape();
    let d = s.d_model as f64;
    let q = (s.n_q_heads * s.d_head) as f64;
    let kv = (s.n_kv_heads * s.d_head) as f64;
    let ffn_projections = if s.mlp.activation == Activation::Relu2 {
        2.0
    } else {
        3.0
    };
    let gate_weights = cfg.gate_rank().map_or(0.0, |rank| {
        // Two sublayers, each with a read down/up projection and an optional
        // widened-residual write to one scalar per branch.
        2.0 * cfg.residual_width() as f64 * (2 * rank + cfg.branches().unwrap_or(0)) as f64
    });
    let block_weights =
        2.0 * d * (q + kv) + ffn_projections * d * s.mlp.hidden as f64 + gate_weights;
    let repeated = f64::from(depth);
    let scale = 6.0 * tokens as f64;
    (
        scale * (repeated * block_weights + s.vocab_size as f64 * d),
        2.0 * scale * positions as f64 * q * repeated,
    )
}
