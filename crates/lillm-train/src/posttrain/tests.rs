#![allow(clippy::unwrap_used)]

use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use lillm_core::config::ModelConfig;
use lillm_core::model::{InitConfig, Model};
use lillm_data::dataset::{Document, Split};
use lillm_data::tokenizer::{
    BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, PretokenizerProfile,
};

use super::data::{
    BatchLayout, PreferenceBatch, ResponseBatch, ResponseExample, instruction_fixture,
    story_instruction,
};
use super::lora::model_fingerprint;
use super::*;

pub(super) fn model(seed: u64, layers: usize, device: &Device) -> Model {
    let cfg = ModelConfig::from_toml_str(&format!(
        "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n[shape]\nn_layers={layers}\nvocab_size=263\nd_model=8\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=128\n[shape.mlp]\nhidden=16\n[embeddings]\ntied=false"
    )).unwrap();
    Model::new(
        &cfg,
        &InitConfig {
            seed,
            ..InitConfig::default()
        },
        device,
    )
    .unwrap()
}

pub(super) fn tokenizer() -> BpeTokenizer {
    BpeTokenizer::train(
        &["original test story"],
        263,
        PretokenizerProfile::LillmDefault,
    )
    .unwrap()
}

pub(super) const LAYOUT: BatchLayout = BatchLayout {
    pad: BpeTokenizer::PAD_ID,
    vocab: 263,
    context: 128,
};

pub(super) fn optimiser() -> StageOptimisation {
    let mut recipe = StageOptimisation::default();
    recipe.adamw.rate.peak_lr = 0.02;
    recipe
}

fn near(a: f64, b: f64, tolerance: f64, description: &str) {
    assert!(
        (a - b).abs() <= tolerance,
        "{description}: {a} differs from {b}"
    );
}

fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec().unwrap()
}

fn one_batch(device: &Device) -> ResponseBatch {
    let ex = ResponseExample::from_tokens(
        vec![BpeTokenizer::BOS_ID, 4],
        &[8, 9, BpeTokenizer::EOS_ID],
        32,
    )
    .unwrap();
    ResponseBatch::new(&[ex], LAYOUT, device).unwrap()
}

#[test]
fn response_masks_include_terminators_and_reject_truncation() {
    let tok = tokenizer();
    let template = ChatTemplate::Lillm;
    let ex = ResponseExample::from_chat(&tok, template, "p", "ab", 128).unwrap();
    let full = template.render(
        &tok,
        &[
            ChatMessage::new(ChatRole::User, "p"),
            ChatMessage::new(ChatRole::Assistant, "ab"),
        ],
    );
    assert_eq!(
        ex.tokens(),
        full,
        "SFT should use the existing chat controls"
    );
    let mask = ex.target_mask().collect::<Vec<_>>();
    let selected = ex.tokens()[1..]
        .iter()
        .zip(mask)
        .filter_map(|(&id, keep)| keep.then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(
        selected,
        [97, 98, tok.sep_id(), tok.eos_id()],
        "shifted mask must include the first answer byte and both terminators"
    );
    assert!(
        ResponseExample::from_chat(&tok, template, "p", "ab", ex.tokens().len() - 2).is_err(),
        "overflow must not shorten the reference response"
    );
    assert!(
        ResponseExample::from_chat(&tok, template, "p", " \n", 128).is_err(),
        "a terminator alone must not make an empty answer valid"
    );
    let other = ResponseExample::from_tokens(vec![tok.bos_id()], &[97], 128).unwrap();
    let device = Device::flex();
    let batch = ResponseBatch::new(&[ex, other], LAYOUT, &device).unwrap();
    let mask = batch.loss_mask().to_data().try_to_vec::<bool>().unwrap();
    assert_eq!(
        mask.iter().filter(|&&b| b).count(),
        5,
        "right padding must not count as a target"
    );
    let short = &mask[mask.len() / 2..];
    assert!(
        short[0] && short[1..].iter().all(|&label| !label),
        "shorter row must preserve only its first next-token label"
    );
}

#[test]
fn instruction_conversion_preserves_source_split_and_prefix() {
    let mut story = Document {
        id: "local".into(),
        split: Split::Train,
        sha256: [0; 32],
        text: "Mira waved. The boat left.".into(),
        title: None,
        characters: None,
        setting: None,
    };
    let instruction = story_instruction(&story).unwrap();
    assert_eq!(
        instruction.prompt, "Continue this story:\nMira waved.",
        "only the first complete sentence belongs in the prompt"
    );
    assert_eq!(
        instruction.response, "The boat left.",
        "the source suffix is the target"
    );
    story.split = Split::Validation;
    assert!(
        story_instruction(&story).is_none(),
        "never derive training instructions from held-out sources"
    );
    let train = instruction_fixture(Split::Train);
    for item in instruction_fixture(Split::Validation)
        .into_iter()
        .chain(instruction_fixture(Split::Test))
    {
        assert!(
            train
                .iter()
                .all(|other| other.id != item.id && other.response != item.response),
            "held-out fixture story must not appear in train"
        );
    }
}

#[test]
fn full_sft_masks_label_gradients_and_updates_model() {
    let device = Device::flex().autodiff();
    let input =
        Tensor::from_data(TensorData::new(vec![0.4f32; 12], [1, 4, 3]), &device).require_grad();
    let targets = Tensor::from_data(TensorData::new(vec![99_i32, 0, 1, 99], [1, 4]), &device);
    let mask = Tensor::from_data(
        TensorData::new(vec![false, true, true, false], [1, 4]),
        &device,
    );
    let nll = masked_cross_entropy(input.clone(), targets, mask).unwrap();
    near(nll.loss.into_scalar(), 3f64.ln(), 1e-6, "uniform CE");
    let grads = read(input.grad(&nll.sum_nll.backward()).unwrap());
    assert_eq!(
        &grads[..3],
        &[0.0; 3],
        "prompt label must have zero gradient"
    );
    assert_eq!(&grads[9..], &[0.0; 3], "pad label must have zero gradient");
    near(
        f64::from(grads[3]),
        -2.0 / 3.0,
        1e-6,
        "response target gradient",
    );
    let mut trainer = FullTrainer::new(model(9, 1, &device), optimiser()).unwrap();
    let batch = one_batch(&device);
    let first = trainer.sft_step(&batch, 1.0).unwrap();
    assert!(
        first.update.update_l2 > 0.0,
        "full AdamW must mutate base weights"
    );
    assert_eq!(
        first.response_tokens, 3,
        "SFT counts answer labels including EOS"
    );
    assert!(
        sft_objective(trainer.model(), &batch, None)
            .unwrap()
            .loss
            .into_scalar::<f64>()
            < first.loss,
        "one full step must improve the fixture response NLL"
    );
}

#[test]
fn full_sft_native_resume_restores_adamw_and_rejects_another_recipe() {
    use lillm_core::units::OptimizerStep;
    use uuid::Uuid;

    use crate::checkpoint::{CheckpointKind, Lineage, Metadata};
    use crate::config::{DataIdentity, Precision};

    let device = Device::flex().autodiff();
    let base = model(9, 1, &device);
    let config = optimiser();
    let batch = one_batch(&device);
    let mut continuous = FullTrainer::new(base.clone(), config).unwrap();
    continuous.sft_step(&batch, 0.5).unwrap();
    let root = tempfile::tempdir().unwrap();
    let metadata = Metadata {
        stage: Stage::Sft,
        kind: CheckpointKind::Periodic,
        lineage: Lineage {
            run_id: Uuid::now_v7(),
            job_id: Uuid::now_v7(),
            attempt: 1,
            parent: None,
        },
        model: base.config().clone(),
        recipe_digest: Sha256Digest::of(b"fixed test recipe"),
        data: DataIdentity {
            dataset: Sha256Digest::of(b"fixed test data"),
            tokenizer: Sha256Digest::of(b"fixed test tokenizer"),
        },
        precision: Precision::F32,
        step: OptimizerStep::new(1),
    };
    let saved = checkpoint::stage_model(
        root.path(),
        metadata,
        continuous.model(),
        continuous.optimizer(),
        &1_u64,
    )
    .unwrap()
    .publish()
    .unwrap();
    let (mut resumed, _, _) =
        FullTrainer::restore_native::<u64>(&saved.path, base.clone(), config).unwrap();
    let expected = continuous.sft_step(&batch, 0.75).unwrap();
    let actual = resumed.sft_step(&batch, 0.75).unwrap();
    assert_eq!(
        expected.update.update_l2, actual.update.update_l2,
        "resume keeps AdamW moments"
    );
    assert_eq!(
        model_fingerprint(continuous.model()).unwrap(),
        model_fingerprint(resumed.model()).unwrap(),
        "the next update after native restore is bitwise identical"
    );
    let mut incompatible = config;
    incompatible.adamw.beta2 = 0.99;
    assert!(
        FullTrainer::restore_native::<u64>(&saved.path, base, incompatible).is_err(),
        "resume cannot use differently configured AdamW state"
    );
}

#[derive(Default)]
struct Tracked(bool);
impl ModuleVisitor for Tracked {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0 |= param.val().is_require_grad();
    }
}

#[test]
fn lora_learns_only_factors_and_requires_exact_base_on_reload() {
    let device = Device::flex().autodiff();
    let native = model(12, 1, &device);
    let batch = one_batch(&device);
    let base_id = Sha256Digest::of(b"checkpoint A");
    let base_hash = model_fingerprint(&native).unwrap();
    let config = LoraConfig {
        rank: 2,
        alpha: 4.0,
        targets: [
            Projection::Q,
            Projection::K,
            Projection::V,
            Projection::O,
            Projection::Up,
            Projection::Down,
        ]
        .into(),
        seed: 12,
    };
    let mut trainer = LoraTrainer::new(native.clone(), base_id, config, optimiser()).unwrap();
    let mut tracked = Tracked::default();
    trainer.base().visit(&mut tracked);
    assert!(!tracked.0, "base must not retain gradients");
    let logits = native
        .forward(batch.forward_on(&device, None))
        .unwrap()
        .logits;
    let baseline = read(logits);
    assert_eq!(
        read(trainer.logits(&batch).unwrap()),
        baseline,
        "zero initial delta must be exact"
    );
    let (active, total) = trainer.counts().unwrap();
    assert!(
        active.get() < total.get(),
        "base must be excluded from trainable parameter count"
    );
    let initial = trainer.step(&batch, 1.0).unwrap();
    assert!(
        initial.update.update_l2 > 0.0,
        "the zero factor must receive a learning signal"
    );
    trainer.step(&batch, 1.0).unwrap();
    assert_eq!(
        model_fingerprint(trainer.base()).unwrap(),
        base_hash,
        "base bytes must remain unchanged after AdamW"
    );
    assert!(
        trainer
            .optimizer()
            .membership()
            .iter()
            .all(|m| m.assignment.group == crate::optim::Group::Adapter),
        "optimizer must never have a base slot"
    );
    let adapted = read(trainer.logits(&batch).unwrap());
    assert_ne!(
        adapted, baseline,
        "unmerged adapter must change logits after learning"
    );
    let merged = trainer.merged().unwrap();
    let merged_logits = read(
        merged
            .forward(batch.forward_on(&merged.device(), None))
            .unwrap()
            .logits,
    );
    for (&a, &b) in adapted.iter().zip(&merged_logits) {
        near(a.into(), b.into(), 2e-6, "merged logits");
    }
    let artefact = serde_json::to_string(&trainer.artifact().unwrap()).unwrap();
    let parsed = || serde_json::from_str::<LoraArtifact>(&artefact).unwrap();
    let reloaded =
        LoraTrainer::from_artifact(native.clone(), base_id, parsed(), optimiser()).unwrap();
    assert_eq!(
        read(reloaded.logits(&batch).unwrap()),
        adapted,
        "factor bits and model logits must survive reload"
    );
    assert!(
        LoraTrainer::from_artifact(
            native.clone(),
            Sha256Digest::of(b"checkpoint B"),
            parsed(),
            optimiser()
        )
        .is_err(),
        "reject wrong checkpoint digest despite equal weights"
    );
    assert!(
        LoraTrainer::from_artifact(model(13, 1, &device), base_id, parsed(), optimiser()).is_err(),
        "reject same-architecture base with different values despite equal declared IDs"
    );
    let mut tampered: serde_json::Value = serde_json::from_str(&artefact).unwrap();
    tampered["config"]["alpha"] = 8.0.into();
    assert!(
        LoraTrainer::from_artifact(
            native,
            base_id,
            serde_json::from_value(tampered).unwrap(),
            optimiser()
        )
        .is_err(),
        "reject tampered scale"
    );
}

#[test]
fn dpo_matches_logistic_oracle_and_improves_preference() {
    let device = Device::flex().autodiff();
    let margins = Tensor::from_floats([-500.0, -0.5, 0.0, 1.5, 500.0], &device).require_grad();
    let loss = preference(margins.clone(), 0.8);
    let grad = read(margins.grad(&loss.clone().sum().backward()).unwrap());
    for ((x, got), g) in [-500.0f64, -0.5, 0.0, 1.5, 500.0]
        .into_iter()
        .zip(read(loss))
        .zip(grad)
    {
        near(
            got.into(),
            (-0.8 * x).exp().ln_1p(),
            1e-6,
            "DPO f64 logistic loss",
        );
        near(
            g.into(),
            -0.8 / (1.0 + (0.8 * x).exp()),
            1e-6,
            "DPO derivative sign and magnitude",
        );
    }
    let chosen = ResponseExample::from_tokens(vec![1, 4], &[10, BpeTokenizer::EOS_ID], 32).unwrap();
    let rejected =
        ResponseExample::from_tokens(vec![1, 4], &[11, BpeTokenizer::EOS_ID], 32).unwrap();
    let batch = PreferenceBatch::new(&[chosen], &[rejected], LAYOUT, &device).unwrap();
    // AdamW's first move is about `rate` per parameter regardless of gradient
    // magnitude; at 0.02 on this 8-wide fixture it overshoots the preference
    // before recovering. 0.005 stays in the local regime the derivative describes.
    let mut recipe = optimiser();
    recipe.adamw.rate.peak_lr = 0.005;
    let mut trainer = DpoTrainer::new(model(21, 1, &device), recipe, 0.8).unwrap();
    let reference = model_fingerprint(&trainer.reference).unwrap();
    let mut previous = trainer.step(&batch, 1.0).unwrap().0;
    near(
        previous.loss,
        2f64.ln(),
        1e-6,
        "same-checkpoint DPO initial loss",
    );
    for _ in 0..6 {
        let current = trainer.evaluate(&batch).unwrap();
        assert!(
            current.margin > previous.margin && current.loss < previous.loss,
            "each DPO step must prefer the chosen sequence more: {previous:?} -> {current:?}"
        );
        previous = trainer.step(&batch, 1.0).unwrap().0;
    }
    assert_eq!(
        model_fingerprint(&trainer.reference).unwrap(),
        reference,
        "DPO reference must not change"
    );
}

#[test]
fn distillation_matches_f64_oracle_detaches_teacher_and_updates_student() {
    let device = Device::flex().autodiff();
    let data = |values: Vec<f32>| {
        Tensor::from_data(TensorData::new(values, [1, 2, 3]), &device).require_grad()
    };
    let teacher = data(vec![1.0, -2.0, 0.5, f32::NAN, 1.0, 0.0]);
    let student = data(vec![-0.5, 0.25, 2.0, 0.0, 12.0, -2.0]);
    let mask = Tensor::from_data(TensorData::new(vec![true, false], [1, 2]), &device);
    let temp = 2.3_f64;
    let probs = |z: [f64; 3]| {
        let e = z.map(|v| (v / temp).exp());
        let sum = e.iter().sum::<f64>();
        e.map(|v| v / sum)
    };
    let p = probs([1.0, -2.0, 0.5]);
    let q = probs([-0.5, 0.25, 2.0]);
    let oracle = p.iter().zip(q).map(|(&p, q)| p * (p / q).ln()).sum::<f64>();
    near(
        distillation(teacher.clone(), teacher.clone(), mask.clone(), temp).into_scalar(),
        0.0,
        1e-6,
        "identical softened distributions",
    );
    let loss = distillation(student.clone(), teacher.clone(), mask, temp).mul_scalar(temp.powi(2));
    near(
        loss.clone().into_scalar(),
        oracle * temp.powi(2),
        1e-6,
        "teacher-to-student KL with temperature squared",
    );
    let grad = loss.backward();
    assert!(
        teacher.grad(&grad).is_none(),
        "teacher must not be in the graph even when its logits require gradients"
    );
    let s = read(student.grad(&grad).unwrap());
    for ((got, q), p) in s[..3].iter().zip(q).zip(p) {
        near(
            (*got).into(),
            temp * (q - p),
            1e-6,
            "temperature-scaled student derivative",
        );
    }
    assert_eq!(s[3..], [0.0; 3], "masked logit gradients must be zero");
    let mut trainer = DistillTrainer::new(
        model(3, 1, &device),
        model(9, 2, &device),
        optimiser(),
        DistillConfig {
            temperature: 2.0,
            alpha: 0.75,
            teacher_loop_count: None,
        },
        [Sha256Digest::of(b"same tokenizer"); 2],
    )
    .unwrap();
    let teacher_bytes = model_fingerprint(&trainer.teacher).unwrap();
    let batch = one_batch(&device);
    let (before, update) = trainer.step(&batch, 1.0).unwrap();
    let (after, _) = trainer.step(&batch, 1.0).unwrap();
    assert!(
        update.update_l2 > 0.0 && after.loss < before.loss,
        "a real student update must lower the mixture on the controlled fixture"
    );
    assert_eq!(
        model_fingerprint(&trainer.teacher).unwrap(),
        teacher_bytes,
        "teacher weights must remain unchanged"
    );
}
