use burn::module::{Module, Param};
use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::{TensorData, Transaction};
use rand_chacha::ChaCha20Rng;

use crate::config::HashedNgramConfig;
use crate::ngram::History;

use super::mlp::linear;
use super::{InitConfig, MatrixStd, ModelError, normal_param, normal_param_with_zero_prefix};

#[derive(Module, Debug)]
pub(super) struct NgramLayer {
    bigram: Option<Param<Tensor<2>>>,
    trigram: Option<Param<Tensor<2>>>,
    projection: Param<Tensor<2>>,
}

pub(super) struct NgramInput<'a> {
    pub tokens: &'a Tensor<2, Int>,
    pub positions: &'a Tensor<2, Int>,
    pub mask: &'a Tensor<4, Bool>,
    pub vocab_size: usize,
}

impl NgramLayer {
    pub(super) fn new(
        cfg: &HashedNgramConfig,
        d_model: usize,
        init: &InitConfig,
        rng: &mut ChaCha20Rng,
        device: &Device,
    ) -> Self {
        let mut table = |order| {
            cfg.tables().find(|&(n, _)| n == order).map(|(_, buckets)| {
                normal_param_with_zero_prefix(
                    rng,
                    [buckets as usize + 1, cfg.width],
                    init.embedding_std,
                    device,
                    cfg.width,
                )
            })
        };
        let bigram = table(2);
        let trigram = table(3);
        let input = cfg.projection_width();
        let std = match init.matrix_std {
            MatrixStd::FanInHalf => (input as f64).sqrt().recip(),
        };
        let projection = normal_param(rng, [d_model, input], std, device);
        Self {
            bigram,
            trigram,
            projection,
        }
    }

    /// Gather `[B,T,width]` per order, concatenate on the last axis and apply
    /// one bias-free `[d_model,orders*width]` projection. The residual addition
    /// happens outside this module, before any replication into branches.
    pub(super) fn project(
        &self,
        cfg: &HashedNgramConfig,
        input: NgramInput<'_>,
        history: &mut [History],
    ) -> Result<Tensor<3>, ModelError> {
        let [b, t] = input.tokens.dims();
        let device = input.tokens.device();
        let [bigram, trigram] = bucket_ids(cfg, input, history)?;
        let collect = |table: &Param<Tensor<2>>, ids| {
            let indices = Tensor::from_data(TensorData::new(ids, [b * t]), &device);
            lookup(table, indices).reshape([b, t, cfg.width])
        };
        let reads = match (&self.bigram, &self.trigram) {
            (Some(big), Some(tri)) => {
                Tensor::cat(vec![collect(big, bigram), collect(tri, trigram)], 2)
            }
            (Some(big), None) => collect(big, bigram),
            (None, Some(tri)) => collect(tri, trigram),
            (None, None) => unreachable!("hashed n-gram memory requires a table"),
        };
        Ok(linear(reads, &self.projection))
    }
}

fn lookup(table: &Param<Tensor<2>>, indices: Tensor<1, Int>) -> Tensor<2> {
    let rows = indices.dims()[0];
    let table = table.val();
    let width = table.dims()[1];
    let reserved = indices
        .clone()
        .equal_elem(0)
        .reshape([rows, 1])
        .expand([rows, width]);
    // Mask after the differentiable select so row zero receives no gradient.
    // Nonzero duplicates use the backend's additive select backward.
    table.select(0, indices).mask_fill(reserved, 0.0)
}

/// Run the reference hash on host using O(BT) metadata in one readback, not
/// the quadratic attention mask. Transfer bucket IDs back for device-resident
/// table reads. All validation precedes a cached history mutation.
fn bucket_ids(
    cfg: &HashedNgramConfig,
    input: NgramInput<'_>,
    history: &mut [History],
) -> Result<[Vec<i32>; 2], ModelError> {
    let [b, t] = input.tokens.dims();
    let [_, _, queries, total] = input.mask.dims();
    let depth = cfg.max_order();
    let start = total - t;
    let offsets = (0..b)
        .flat_map(|_| {
            (start..total).flat_map(|pos| (0..depth).map(move |lag| pos.saturating_sub(lag) as i32))
        })
        .collect();
    let device = input.tokens.device();
    let indices = Tensor::<3, Int>::from_data(TensorData::new(offsets, [b, t, depth]), &device);
    let allowed = if queries == 1 {
        // A broadcast padding mask has a single query row. It is also valid
        // to use this case for one explicit query row during decoding.
        input
            .mask
            .clone()
            .reshape([b, total])
            .gather(1, indices.reshape([b, t * depth]))
            .reshape([b, t, depth])
    } else {
        input.mask.clone().reshape([b, t, total]).gather(2, indices)
    };
    let data = Transaction::default()
        .register(input.tokens.clone())
        .register(input.positions.clone())
        .register(allowed)
        .try_execute()
        .map_err(|_| ModelError::NgramMetadata)?;
    let [tokens, positions, allowed]: [TensorData; 3] =
        data.try_into().map_err(|_| ModelError::NgramMetadata)?;
    let tokens = tokens
        .try_into_vec_as::<i64>()
        .map_err(|_| ModelError::NgramMetadata)?;
    let positions = positions
        .try_into_vec_as::<i64>()
        .map_err(|_| ModelError::NgramMetadata)?;
    let allowed = allowed
        .try_into_vec_as::<bool>()
        .map_err(|_| ModelError::NgramMetadata)?;
    if tokens
        .iter()
        .any(|&id| id < 0 || id >= input.vocab_size as i64)
        || positions.iter().any(|&position| position < 0)
    {
        return Err(ModelError::Index);
    }
    let mut ids = std::array::from_fn(|_| Vec::new());
    let mut counts = [0; 2];
    for (order, buckets) in cfg.tables() {
        let index = usize::from(order - 2);
        ids[index].reserve_exact(b * t);
        counts[index] = buckets;
    }
    for row in 0..b {
        let mut local = History::default();
        let tail = history.get_mut(row).unwrap_or(&mut local);
        for i in row * t..(row + 1) * t {
            let keys = tail.consume(
                tokens[i] as u32,
                positions[i],
                &allowed[i * depth..(i + 1) * depth],
            );
            for index in 0..2 {
                if counts[index] != 0 {
                    let order = index as u8 + 2;
                    let id = keys[index].map_or(0, |key| key.bucket(cfg, order, counts[index]));
                    ids[index].push(id as i32);
                }
            }
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests;
