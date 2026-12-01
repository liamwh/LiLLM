//! Inference-only key/value history, addressed by logical layer.

use std::mem::{size_of, size_of_val};

use burn::module::ParamId;
use burn::prelude::{Device, Tensor};
use burn::tensor::DType;
use thiserror::Error;

use crate::config::ModelConfig;
use crate::ngram::History;

use super::{LogicalLayer, ModelError, resolve_loop_count};

/// An inference session's checkpoint, tokenizer/mask semantics and fixed runtime depth.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    /// Digest of the model checkpoint (architecture digest for an unkeyed cache).
    pub model_digest: String,
    /// Tokenizer and position/mask semantics digest (empty for an unkeyed cache).
    pub tokenizer_digest: String,
    /// Fixed recurrence count; absent for non-loop models.
    pub loop_count: Option<u32>,
}

/// Invalid cache construction or use.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum KvCacheError {
    /// Model, tokenizer, runtime depth, batch or device does not match.
    #[error(
        "cache key, model, batch or device does not match; reset or re-prefill with a new cache"
    )]
    Mismatch,
    /// Capacity arithmetic overflowed or batch was zero.
    #[error("invalid batch or cache capacity overflow")]
    Capacity,
    /// The cache only supports floating dtypes supported by its device.
    #[error("unsupported KV cache dtype")]
    Dtype,
    /// Append would exceed the architecture's context limit.
    #[error("KV cache append would exceed the context limit")]
    ContextLimit,
    /// No caching of a live autodiff graph.
    #[error("KV cache requires a non-autodiff device and model")]
    Autodiff,
}

/// Phase containing a logical layer in execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerPhase {
    /// One non-recurrent decoder block.
    Dense,
    /// Prelude in a recurrent decoder.
    Prelude,
    /// An iteration through the shared core.
    Core,
    /// Coda in a recurrent decoder.
    Coda,
}

#[derive(Debug)]
struct Slot {
    logical: LogicalLayer,
    phase: LayerPhase,
    tensors: Option<(Tensor<4>, Tensor<4>)>,
}

/// K and V `[B,Hkv,T,Dh]`, one slot per execution of a block. Storage grows
/// geometrically and only copies existing prefixes when capacity must grow.
#[derive(Debug)]
pub struct KvCache {
    key: CacheKey,
    architecture_digest: String,
    batch: usize,
    slots: Vec<Slot>,
    heads: usize,
    width: usize,
    limit: usize,
    len: usize,
    capacity: usize,
    dtype: DType,
    device: Device,
    binding: Option<ParamId>,
    ngram_history: Vec<History>,
}

impl KvCache {
    /// Construct an empty cache scoped to this architecture and model instance.
    /// Use [`Self::new_keyed`] to include checkpoint and tokenizer identities.
    pub fn new(
        cfg: &ModelConfig,
        batch: usize,
        loop_count: Option<u32>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, ModelError> {
        Self::new_keyed(
            cfg,
            batch,
            CacheKey {
                model_digest: cfg.digest(),
                tokenizer_digest: String::new(),
                loop_count,
            },
            dtype,
            device,
        )
    }

    /// Construct an empty cache for a fixed checkpoint and tokenization session.
    /// Call [`Self::check_key`] before using it in a subsequent session.
    pub fn new_keyed(
        cfg: &ModelConfig,
        batch: usize,
        key: CacheKey,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, ModelError> {
        if device.is_autodiff() {
            return Err(KvCacheError::Autodiff.into());
        }
        if !matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16)
            || !device.supports_dtype(dtype)
        {
            return Err(KvCacheError::Dtype.into());
        }
        let r = resolve_loop_count(cfg, key.loop_count)?;
        let s = cfg.shape();
        let depth = cfg.recurrence().map_or(s.n_layers, |lp| {
            lp.prelude_layers + lp.core_layers * r + lp.coda_layers
        }) as usize;
        let history_rows = if cfg.ngram_memory().is_some() {
            batch
        } else {
            0
        };
        let max_capacity = [
            batch,
            depth,
            s.n_kv_heads,
            s.d_head,
            s.context_length,
            2,
            dtype.size(),
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul);
        if batch == 0
            || max_capacity
                .zip(Self::ngram_history_bytes(cfg, batch))
                .and_then(|(kv, history)| kv.checked_add(history))
                .is_none()
        {
            return Err(KvCacheError::Capacity.into());
        }
        let mut ngram_history = Vec::new();
        ngram_history
            .try_reserve_exact(history_rows)
            .map_err(|_| KvCacheError::Capacity)?;
        ngram_history.resize(history_rows, History::default());
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(depth)
            .map_err(|_| KvCacheError::Capacity)?;
        let mut add = |physical_block, iteration, phase| {
            slots.push(Slot {
                logical: LogicalLayer {
                    physical_block,
                    iteration,
                },
                phase,
                tensors: None,
            })
        };
        if let Some(lp) = cfg.recurrence() {
            let p = lp.prelude_layers as usize;
            let c = p + lp.core_layers as usize;
            for i in 0..p {
                add(i, 0, LayerPhase::Prelude);
            }
            for iteration in 1..=r {
                for i in p..c {
                    add(i, iteration, LayerPhase::Core);
                }
            }
            for i in c..s.n_layers as usize {
                add(i, 0, LayerPhase::Coda);
            }
        } else {
            for i in 0..s.n_layers as usize {
                add(i, 0, LayerPhase::Dense);
            }
        }
        Ok(Self {
            key,
            architecture_digest: cfg.digest(),
            batch,
            slots,
            heads: s.n_kv_heads,
            width: s.d_head,
            limit: s.context_length,
            len: 0,
            capacity: 0,
            dtype,
            device: device.clone(),
            binding: None,
            ngram_history,
        })
    }

    /// The fixed key supplied at construction.
    pub fn key(&self) -> &CacheKey {
        &self.key
    }

    /// Reject reuse under different checkpoint, tokenizer/mask semantics or depth.
    pub fn check_key(&self, key: &CacheKey) -> Result<(), KvCacheError> {
        if self.key == *key {
            Ok(())
        } else {
            Err(KvCacheError::Mismatch)
        }
    }

    /// Current common prefix length in tokens per batch row.
    pub fn cache_len(&self) -> usize {
        self.len
    }

    /// Clear all histories and release tensor memory. The key remains fixed.
    pub fn reset(&mut self) {
        self.len = 0;
        self.capacity = 0;
        self.binding = None;
        self.ngram_history.fill(History::default());
        for slot in &mut self.slots {
            slot.tensors = None;
        }
    }

    /// Fixed n-gram history bytes reserved for this architecture and batch.
    /// Returns `None` if the byte size overflows `usize`.
    pub fn ngram_history_bytes(cfg: &ModelConfig, batch: usize) -> Option<usize> {
        batch.checked_mul(if cfg.ngram_memory().is_some() {
            size_of::<History>()
        } else {
            0
        })
    }

    /// Resident K/V and n-gram history bytes, excluding other metadata and
    /// caller-held snapshots.
    pub fn bytes(&self) -> usize {
        self.capacity
            * self.batch
            * self.heads
            * self.width
            * self.slots.len()
            * 2
            * self.dtype.size()
            + size_of_val(self.ngram_history.as_slice())
    }

    /// Return the layer's phase and K/V prefix views, if that layer has a history.
    pub fn layer(&self, logical: LogicalLayer) -> Option<(LayerPhase, Tensor<4>, Tensor<4>)> {
        let slot = self.slots.iter().find(|s| s.logical == logical)?;
        let (k, v) = slot.tensors.as_ref()?;
        Some((
            slot.phase,
            k.clone().narrow(2, 0, self.len),
            v.clone().narrow(2, 0, self.len),
        ))
    }

    pub(super) fn check_append(
        &self,
        architecture: &str,
        binding: ParamId,
        batch: usize,
        new: usize,
        loops: Option<u32>,
        device: &Device,
    ) -> Result<usize, KvCacheError> {
        if device.is_autodiff() {
            return Err(KvCacheError::Autodiff);
        }
        if self.architecture_digest != architecture
            || self.key.loop_count != loops
            || self.batch != batch
            || self.device != *device
            || self.binding.is_some_and(|id| id != binding)
        {
            return Err(KvCacheError::Mismatch);
        }
        match self.len.checked_add(new) {
            Some(total) if total <= self.limit => Ok(total),
            _ => Err(KvCacheError::ContextLimit),
        }
    }

    pub(super) fn ngram_history(&mut self) -> &mut [History] {
        &mut self.ngram_history
    }

    pub(super) fn append(
        &mut self,
        index: usize,
        k: Tensor<4>,
        v: Tensor<4>,
        total: usize,
    ) -> (Tensor<4>, Tensor<4>) {
        let start = self.len;
        let capacity = self.next_capacity(total);
        let opts = (&self.device, self.dtype);
        let new_storage = |old: Option<Tensor<4>>, incoming: Tensor<4>| {
            let dtype = incoming.dtype();
            let incoming = incoming.cast(self.dtype);
            if start == 0 {
                // At prefill, the projected K/V already occupy exactly the needed shape.
                let prefix = incoming.clone().cast(dtype);
                return (incoming, prefix);
            }
            let mut storage = match old {
                Some(old) if self.capacity == capacity => old,
                old => {
                    let mut replacement =
                        Tensor::zeros([self.batch, self.heads, capacity, self.width], opts);
                    if let Some(old) = old {
                        replacement = replacement.slice_assign(
                            burn::prelude::s![.., .., ..start, ..],
                            old.narrow(2, 0, start),
                        );
                    }
                    replacement
                }
            };
            storage = storage.slice_assign(burn::prelude::s![.., .., start..total, ..], incoming);
            let prefix = if total == capacity {
                storage.clone()
            } else {
                storage.clone().narrow(2, 0, total)
            }
            .cast(dtype);
            (storage, prefix)
        };
        let (old_k, old_v) = self.slots[index].tensors.take().unzip();
        let (k_store, k_prefix) = new_storage(old_k, k);
        let (v_store, v_prefix) = new_storage(old_v, v);
        self.slots[index].tensors = Some((k_store, v_store));
        (k_prefix, v_prefix)
    }

    fn next_capacity(&self, total: usize) -> usize {
        if self.capacity < total {
            total.max((self.capacity * 2).min(self.limit))
        } else {
            self.capacity
        }
    }

    pub(super) fn commit(&mut self, total: usize, binding: ParamId) {
        self.capacity = self.next_capacity(total);
        self.len = total;
        self.binding = Some(binding);
    }
}
