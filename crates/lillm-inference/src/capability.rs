//! Configuration-specific eligibility for the portable export formats.

use lillm_core::config::{Family, ModelConfig, PreNorm, Residual};
use lillm_core::registry::count_unique_parameters;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile, SpecialTokens};
use serde::{Deserialize, Serialize};

use crate::export_support::MAX_WEIGHTS;

/// The exact requested GGUF weight representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufPrecision {
    /// Original FP32 weights.
    F32,
    /// llama.cpp's signed 8-bit block quantisation.
    Q8_0,
    /// llama.cpp's mixed Q4_K/Q6_K recipe, not custom INT4 or Q4_0.
    #[serde(rename = "q4_k_m")]
    Q4KM,
}

/// A portable export with its runtime-specific options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportTarget {
    /// Canonical native FP32 bundle.
    SafeTensors,
    /// Dynamic full-prefix FP32 graph, with fixed-depth Loop unrolling.
    Onnx {
        /// Required on Loop; forbidden on Dense and Qwen-compatible models.
        loop_count: Option<u32>,
    },
    /// Qwen3 full-prefix logits in the pinned llama.cpp CPU runtime.
    Gguf(GgufPrecision),
}

/// Why this exact configuration is outside the export contract.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Unsupported {
    /// An output table would not agree with the canonical tokenizer's IDs.
    #[error(
        "tokenizer has {actual} IDs, model declares {expected}; vocabulary padding is not supported"
    )]
    Vocabulary {
        /// Actual number of token IDs.
        actual: usize,
        /// Model's input/output dimension.
        expected: usize,
    },
    /// ONNX Loop graphs encode a specific, legal number of applications.
    #[error("Loop requires explicit recurrence depth 1..={max}; got {requested:?}")]
    LoopDepth {
        /// Configured hard inference limit.
        max: u32,
        /// Requested fixed depth.
        requested: Option<u32>,
    },
    /// Dense graphs do not take a recurrence option.
    #[error("recurrence depth is only permitted for Loop")]
    UnexpectedLoopDepth,
    /// A valid model can still exceed the bounded export implementation.
    #[error("{0}")]
    Bounds(&'static str),
    /// GatedNorm is supported only by native execution and the canonical bundle.
    #[error(
        "GatedNorm is not supported in {format}; use the canonical SafeTensors bundle with native LiLLM inference"
    )]
    GatedNorm {
        /// Rejected graph format.
        format: &'static str,
    },
    /// Widened gated residual is supported only by native execution and the canonical bundle.
    #[error(
        "widened gated residual is not supported in {format}; use the canonical SafeTensors bundle with native LiLLM inference"
    )]
    GatedResidual {
        /// Rejected graph format.
        format: &'static str,
    },
    /// Hashed n-gram memory is supported only by native execution and the canonical bundle.
    #[error(
        "hashed n-gram memory is not supported in {format}; use the canonical SafeTensors bundle with native LiLLM inference"
    )]
    NgramMemory {
        /// Rejected graph format.
        format: &'static str,
    },
    /// Non-Qwen models are not relabelled to satisfy llama.cpp.
    #[error("GGUF requires the Qwen-compatible architecture, not {0:?}")]
    GgufArchitecture(Family),
    /// The pre-tokeniser and the reserved strings are part of the target contract.
    #[error("GGUF requires the Qwen2 pre-tokeniser and Qwen special-token spellings")]
    GgufTokenizer,
    /// An unaligned input matrix would silently be assigned a different quantiser.
    #[error(
        "{precision:?} requires model width and FFN width divisible by {multiple}; got {model_width} and {ffn_width}"
    )]
    QuantisationWidth {
        /// Requested type, with no format fallback.
        precision: GgufPrecision,
        /// ggml block width required on the contiguous matrix dimension.
        multiple: usize,
        /// Residual stream width.
        model_width: usize,
        /// Input width of the down projection.
        ffn_width: usize,
    },
}

/// Validate the model format before reading tensors or launching a validator.
/// Runtime path/version and actual execution are checked by the corresponding
/// publisher; an eligible configuration is not yet a verified artefact.
pub fn preflight(
    cfg: &ModelConfig,
    tokenizer: &BpeTokenizer,
    target: ExportTarget,
) -> Result<(), Unsupported> {
    let s = cfg.shape();
    if s.vocab_size != tokenizer.vocab_size() {
        return Err(Unsupported::Vocabulary {
            actual: tokenizer.vocab_size(),
            expected: s.vocab_size,
        });
    }
    let graph_format = match target {
        ExportTarget::SafeTensors => None,
        ExportTarget::Onnx { .. } => Some("ONNX"),
        ExportTarget::Gguf(_) => Some("GGUF"),
    };
    if let Some(format) = graph_format {
        if cfg.ngram_memory().is_some() {
            return Err(Unsupported::NgramMemory { format });
        }
        if cfg.residual() == Residual::GatedBranches {
            return Err(Unsupported::GatedResidual { format });
        }
        if cfg.pre_norm() == PreNorm::Gated {
            return Err(Unsupported::GatedNorm { format });
        }
    }
    if s.n_layers > 128
        || count_unique_parameters(cfg).map_or(true, |n| n.get() > MAX_WEIGHTS as u64 / 4)
    {
        return Err(Unsupported::Bounds(
            "export limits are 128 physical blocks and 512 MiB of FP32 weights",
        ));
    }
    match target {
        ExportTarget::SafeTensors => Ok(()),
        ExportTarget::Onnx {
            loop_count: requested,
        } => {
            loop_count(cfg, requested)?;
            if let (Some(r), Some(n)) = (cfg.recurrence(), requested)
                && u64::from(r.prelude_layers)
                    + u64::from(r.coda_layers)
                    + u64::from(r.core_layers) * u64::from(n)
                    > 256
            {
                return Err(Unsupported::Bounds(
                    "ONNX graphs support at most 256 logical block applications",
                ));
            }
            Ok(())
        }
        ExportTarget::Gguf(precision) => {
            if cfg.family() != Family::QwenCompatible {
                return Err(Unsupported::GgufArchitecture(cfg.family()));
            }
            if tokenizer.profile() != PretokenizerProfile::Qwen2
                || tokenizer.specials() != SpecialTokens::qwen()
            {
                return Err(Unsupported::GgufTokenizer);
            }
            if !(s.attention.rope_base as f32).is_finite() {
                return Err(Unsupported::Bounds(
                    "GGUF requires a finite FP32 rotary frequency base",
                ));
            }
            let multiple = match precision {
                GgufPrecision::F32 => return Ok(()),
                GgufPrecision::Q8_0 => 32,
                GgufPrecision::Q4KM => 256,
            };
            if !s.d_model.is_multiple_of(multiple) || !s.mlp.hidden.is_multiple_of(multiple) {
                return Err(Unsupported::QuantisationWidth {
                    precision,
                    multiple,
                    model_width: s.d_model,
                    ffn_width: s.mlp.hidden,
                });
            }
            Ok(())
        }
    }
}

pub(crate) fn loop_count(cfg: &ModelConfig, requested: Option<u32>) -> Result<(), Unsupported> {
    match (cfg.recurrence(), requested) {
        (None, None) => Ok(()),
        (None, Some(_)) => Err(Unsupported::UnexpectedLoopDepth),
        (Some(r), Some(n)) if (1..=r.max_inference_loops).contains(&n) => Ok(()),
        (Some(r), _) => Err(Unsupported::LoopDepth {
            max: r.max_inference_loops,
            requested,
        }),
    }
}
