//! Architecture-only parameter layout and nominal compute accounting.

use serde::Serialize;

use crate::config::{Activation, ConfigError, ModelConfig, TrainingLoops, invalid};
use crate::units::ParamCount;

/// Role of a trainable tensor in the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// Input token table or output head.
    Embedding,
    /// N-gram lookup table with a reserved row, AdamW and zero decay.
    NgramTable,
    /// Bias-free projection of concatenated n-gram lookups.
    NgramProjection,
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
    /// Embeddings, n-gram tables, gains, gate projections and scalars.
    AdamW,
    /// Attention, MLP and n-gram memory projections.
    Muon,
}

/// Contiguous output rows for the true heads of a Q, K or V projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionHeads {
    /// Number of stored heads (query or key/value, not broadcast GQA heads).
    pub count: usize,
    /// Output rows per head.
    pub width: usize,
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
    /// Head layout for Q, K and V only. The output projection has no head split.
    pub attention_heads: Option<AttentionHeads>,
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
    use ParamKind::{
        AttentionMatrix, Embedding, MlpMatrix, NgramProjection, NgramTable, NormGateMatrix,
        NormScale, Scalar,
    };
    let s = cfg.shape();
    let d = s.d_model;
    let kv = s.n_kv_heads * s.d_head;
    let f = s.mlp.hidden;
    let gate_rank = cfg.gate_rank();
    let branches = cfg.branches();
    let width = cfg.residual_width();
    let mut layout = Vec::new();
    let mut add = |name: String, kind, shape: &[usize], alias: Option<&str>, attention_heads| {
        let count = shape
            .iter()
            .try_fold(1u64, |n, &a| n.checked_mul(a as u64))
            .ok_or_else(|| invalid("shape", "parameter tensor count overflows u64"))?;
        layout.push(ParamSpec {
            name,
            kind,
            attention_heads,
            shape: shape.to_vec(),
            count: ParamCount::new(count),
            optimizer_group: match kind {
                AttentionMatrix | MlpMatrix | NgramProjection => OptimGroup::Muon,
                Embedding | NgramTable | NormScale | NormGateMatrix | Scalar => OptimGroup::AdamW,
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
        None,
    )?;
    for i in 0..s.n_layers {
        add(
            format!("blocks.{i}.attn_norm"),
            NormScale,
            &[width],
            None,
            None,
        )?;
        for (path, rows, heads) in [
            ("attn_q", d, s.n_q_heads),
            ("attn_k", kv, s.n_kv_heads),
            ("attn_v", kv, s.n_kv_heads),
        ] {
            add(
                format!("blocks.{i}.{path}"),
                AttentionMatrix,
                &[rows, d],
                None,
                Some(AttentionHeads {
                    count: heads,
                    width: s.d_head,
                }),
            )?;
        }
        let mut block = |path, kind, shape: &[usize]| {
            add(format!("blocks.{i}.{path}"), kind, shape, None, None)
        };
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
    add("final_norm".into(), NormScale, &[d], None, None)?;
    if !cfg.embeddings().tied {
        add("output".into(), Embedding, &[s.vocab_size, d], None, None)?;
    }
    if cfg.recurrence().is_some_and(|r| r.injection_learned) {
        add("loop_injection_alpha".into(), Scalar, &[1], None, None)?;
    }
    if let Some(memory) = cfg.ngram_memory() {
        for (order, buckets) in memory.tables() {
            let name = if order == 2 {
                "ngram.bigram"
            } else {
                "ngram.trigram"
            };
            add(
                name.into(),
                NgramTable,
                &[buckets as usize + 1, memory.width],
                None,
                None,
            )?;
        }
        add(
            "ngram.projection".into(),
            NgramProjection,
            &[d, memory.projection_width()],
            None,
            None,
        )?;
    }
    Ok(layout)
}

/// Count distinct stored parameter elements, including masked n-gram rows.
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
    let [tables, _, projection] = ngram_elements(cfg);
    let total = block * u128::from(s.n_layers) + embeddings + d + alpha + tables + projection;
    u64::try_from(total)
        .map(ParamCount::new)
        .map_err(|_| invalid("shape", "unique parameter count overflows u64"))
}

/// Count distinct elements that can learn, excluding reserved n-gram rows.
pub fn count_trainable_parameters(cfg: &ModelConfig) -> Result<ParamCount, ConfigError> {
    let [_, reserved, _] = ngram_elements(cfg);
    Ok(ParamCount::new(
        count_unique_parameters(cfg)?.get() - reserved as u64,
    ))
}

fn ngram_elements(cfg: &ModelConfig) -> [u128; 3] {
    cfg.ngram_memory().map_or([0; 3], |memory| {
        let rows: u128 = memory
            .tables()
            .map(|(_, buckets)| u128::from(buckets) + 1)
            .sum();
        [
            rows * memory.width as u128,
            memory.projection_width() as u128,
            memory.projection_width() as u128 * cfg.shape().d_model as u128,
        ]
    })
}

/// Extra FP32 storage and table traffic for hashed n-gram memory. Optimiser
/// moments are dense, including reserved rows. No host model offload is assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct NgramCost {
    /// Elements in all lookup tables, including reserved rows.
    pub table_parameters: ParamCount,
    /// Elements in the masked row zero of each table.
    pub reserved_parameters: ParamCount,
    /// Elements in the one bias-free projection.
    pub projection_parameters: ParamCount,
    /// Bytes for all added FP32 parameter tensors.
    pub weight_bytes_fp32: u64,
    /// Two dense FP32 moments for the lookup tables, under either optimiser.
    pub adamw_table_state_bytes_fp32: u64,
    /// Bytes of added moments under all-AdamW.
    pub adamw_state_bytes_fp32: u64,
    /// Bytes of added moments under AdamW tables and one Muon projection moment.
    pub hybrid_state_bytes_fp32: u64,
    /// F32 row bytes read by the forward gathers per executed input slot.
    pub embedding_read_bytes_fp32_per_token: u64,
}

/// Account for extra n-gram weights, dense state and forward embedding reads.
pub fn ngram_cost(cfg: &ModelConfig) -> Result<Option<NgramCost>, ConfigError> {
    let [tables, reserved, projection] = ngram_elements(cfg);
    if tables == 0 {
        return Ok(None);
    }
    let narrow = |n| u64::try_from(n).map_err(|_| invalid("ngram", "FP32 size overflows u64"));
    Ok(Some(NgramCost {
        table_parameters: ParamCount::new(narrow(tables)?),
        reserved_parameters: ParamCount::new(narrow(reserved)?),
        projection_parameters: ParamCount::new(narrow(projection)?),
        weight_bytes_fp32: narrow(4 * (tables + projection))?,
        adamw_table_state_bytes_fp32: narrow(8 * tables)?,
        adamw_state_bytes_fp32: narrow(8 * (tables + projection))?,
        hybrid_state_bytes_fp32: narrow(8 * tables + 4 * projection)?,
        embedding_read_bytes_fp32_per_token: narrow(4 * reserved)?,
    }))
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
/// vocabulary projection is included even when its weights are tied. Hashed
/// memory adds one projection per position before any block or residual-branch
/// expansion. Masks, embedding lookup (see [`ngram_cost`]), pointwise
/// operators, norms and optimiser work aren't included.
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
    let ngram_projection = cfg
        .ngram_memory()
        .map_or(0.0, |memory| d * memory.projection_width() as f64);
    let repeated = f64::from(depth);
    let scale = 6.0 * tokens as f64;
    (
        scale * (repeated * block_weights + s.vocab_size as f64 * d + ngram_projection),
        2.0 * scale * positions as f64 * q * repeated,
    )
}
