//! Bounded reference training, without exposing BF16 as a worker precision.
#![allow(clippy::unwrap_used)]

use approx::assert_relative_eq;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::{Device, Tensor};
use burn::store::ModuleRecord;
use burn::tensor::{DType, TensorData};
use lillm_core::config::ModelConfig;
use lillm_core::loss::masked_cross_entropy;
use lillm_core::model::{ForwardInput, InitConfig, Model};
use lillm_core::units::OptimizerStep;
use lillm_train::optim::{AdamW, GroupedOptimizer, MatrixOptimizer, OptimizerConfig, Rate};
use lillm_train::stability;

fn micro_batch(model: &Model, shift: i32, two_targets: bool) -> (GradientsParams, u64) {
    let device = model.device();
    let logits = model
        .forward_bf16_reference(ForwardInput {
            token_ids: Tensor::from_data(
                TensorData::new(vec![2 + shift, 3 + shift], [1, 2]),
                &device,
            ),
            position_ids: Tensor::from_data([[0i32, 1]], &device),
            attention_mask: Tensor::from_data([[[[true; 2]; 2]]], &device),
            loop_count: None,
        })
        .unwrap()
        .logits;
    let loss = masked_cross_entropy(
        logits,
        Tensor::from_data([[7 + shift, 9 + shift]], &device),
        Tensor::from_data([[two_targets, true]], &device),
    )
    .unwrap();
    assert_eq!(
        loss.sum_nll.dtype(),
        DType::F32,
        "summed FP32 micro-batch loss"
    );
    (
        GradientsParams::from_grads(loss.sum_nll.backward(), model),
        loss.n_valid,
    )
}

fn accumulation(model: &Model, shift: i32) -> (GradientsParams, u64) {
    let mut sum = GradientsParams::new();
    let mut tokens = 0;
    for (offset, full) in [(0, false), (1, true)] {
        let (grads, valid) = micro_batch(model, shift + offset, full);
        tokens += valid;
        stability::accumulate(model, &mut sum, grads).unwrap();
    }
    (sum, tokens)
}

fn f32_values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec().unwrap()
}

fn weights(model: &Model) -> Vec<Vec<f32>> {
    #[derive(Default)]
    struct Weights(Vec<Vec<f32>>);
    impl ModuleVisitor for Weights {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            let val = parameter.val();
            assert_eq!(val.dtype(), DType::F32, "master weight dtype");
            self.0.push(f32_values(val));
        }
    }
    let mut weights = Weights::default();
    model.visit(&mut weights);
    weights.0
}

fn gradient(grads: &GradientsParams, id: ParamId, rank: usize) -> Vec<f32> {
    fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        assert_eq!(tensor.dtype(), DType::F32, "master gradient dtype");
        f32_values(tensor)
    }
    if rank == 1 {
        read(grads.get::<1>(id).unwrap())
    } else {
        read(grads.get::<2>(id).unwrap())
    }
}

fn bf16_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
}

#[test]
fn cpu_bf16_reference_accumulates_and_restores_fp32_master_updates() {
    let cfg = ModelConfig::from_toml_str(
        "schema_version=1\nfamily=\"dense\"\n[shape]\nvocab_size=263\nd_model=8\nn_layers=1\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=4\n[shape.attention]\nqk_norm=true\n[shape.mlp]\nhidden=12",
    )
    .unwrap();
    let device = Device::flex().autodiff();
    let new_model = || {
        Model::new(&cfg, &InitConfig::default(), &device)
            .unwrap()
            .train()
    };
    let model = new_model();
    let adam = AdamW {
        rate: Rate {
            peak_lr: 1e-6,
            peak_decay: 0.0,
        },
        ..AdamW::default()
    };
    let opts = OptimizerConfig {
        matrix: MatrixOptimizer::AdamW(adam),
        embedding: adam,
        scale: adam,
        adapter: adam,
    };
    let mut optimizer = GroupedOptimizer::for_model(&model, opts).unwrap();

    let (a, na) = micro_batch(&model, 0, false);
    let (b, nb) = micro_batch(&model, 1, true);
    let (sum, tokens) = accumulation(&model, 0);
    assert_eq!(
        (na, nb, tokens),
        (1, 2, 3),
        "unequal token counts in the micro-batches"
    );
    let before = weights(&model);
    let mut expected = Vec::new();
    let mut squared_norm = 0.0;
    let mut rounds_away = false;
    for (p, old) in model.parameter_paths().into_iter().zip(&before) {
        let rank = p.shape.len();
        let g1 = gradient(&a, p.id, rank);
        let g2 = gradient(&b, p.id, rank);
        let total = gradient(&sum, p.id, rank);
        assert!(
            total.iter().any(|g| *g != 0.0),
            "nonzero gradient for {}",
            p.path
        );
        let oracle = old
            .iter()
            .zip(g1.into_iter().zip(g2).zip(total))
            .map(|(&weight, ((g1, g2), got))| {
                let want = f64::from(g1) + f64::from(g2);
                assert_eq!(
                    got, want as f32,
                    "sum before token normalisation: {}",
                    p.path
                );
                rounds_away |= got.to_bits() & 0xffff != 0;
                let mean = want / tokens as f64;
                squared_norm += mean * mean;
                // Bias correction cancels the first-step moment coefficients.
                f64::from(weight) - adam.rate.peak_lr * mean / (mean.abs() + adam.epsilon)
            })
            .collect::<Vec<_>>();
        expected.push(oracle);
    }
    assert!(
        rounds_away,
        "fixture must detect loss of low bits in gradient accumulation"
    );

    let (updated, report) = optimizer.step(&model, sum, tokens, 1e6, 1.0).unwrap();
    assert_relative_eq!(
        report.gradients.norm_before_clip,
        squared_norm.sqrt(),
        epsilon = 1e-6
    );
    let after = weights(&updated);
    let mut preserved = false;
    for ((old, updated), want) in before.iter().zip(&after).zip(expected) {
        for ((&old, &updated), expected) in old.iter().zip(updated).zip(want) {
            assert_relative_eq!(f64::from(updated), expected, epsilon = 1.5e-7);
            preserved |= updated != old && bf16_bits(updated) == bf16_bits(old);
        }
    }
    assert!(
        preserved,
        "AdamW must retain updates too small to change a BF16 weight"
    );

    // Exercise the same native payloads as pretrain, but don't publish a
    // manifest that labels the unqualified reference as a runnable recipe.
    let dir = tempfile::tempdir().unwrap();
    let weight_path = dir.path().join("model.bpk");
    let opt_path = dir.path().join("optimizer.bpk");
    updated.clone().into_record().save(&weight_path).unwrap();
    optimizer.save_state(&opt_path).unwrap();
    let restored = new_model()
        .try_load_record(ModuleRecord::load(&weight_path).unwrap())
        .unwrap();
    assert_eq!(
        weights(&restored),
        after,
        "native record retains sub-BF16 master changes"
    );
    let mut restored_opt = GroupedOptimizer::for_model(&restored, opts).unwrap();
    restored_opt
        .load_state(&opt_path, &device, OptimizerStep::new(1))
        .unwrap();

    let (grads, n) = accumulation(&updated, 3);
    let (next, _) = optimizer.step(&updated, grads, n, 1e6, 1.0).unwrap();
    let (grads, n) = accumulation(&restored, 3);
    let (continued, _) = restored_opt.step(&restored, grads, n, 1e6, 1.0).unwrap();
    assert_eq!(
        weights(&continued),
        weights(&next),
        "native FP32 AdamW resume"
    );
}
