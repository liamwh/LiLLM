#![allow(clippy::unwrap_used)]

use burn::module::{ModuleMapper, Param};

use super::super::lora::model_fingerprint;
use super::super::tests::{model, optimiser, tokenizer};
use super::*;

fn near(a: f64, b: f64, tolerance: f64, description: &str) {
    assert!(
        (a - b).abs() <= tolerance,
        "{description}: {a} differs from {b}"
    );
}

fn data(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[test]
fn group_population_variance_and_clipped_objective_match_oracles() {
    let (mean, std, advantage) = group_advantages(&[0.0, 0.25, 1.0], 1e-6);
    near(mean, 5.0 / 12.0, 1e-13, "population mean");
    near(std, (13.0f64 / 72.0).sqrt(), 1e-13, "population deviation");
    near(
        advantage.iter().sum(),
        0.0,
        1e-13,
        "advantages centre within a group",
    );
    assert_eq!(
        group_advantages(&[0.5; 3], 1e-6),
        (0.5, 0.0, vec![0.0; 3]),
        "constant rewards must contribute no reward gradient"
    );
    let device = Device::flex().autodiff();
    let ratio = data(vec![1.5, 0.5, 1.5, 0.5, 1.0], [1, 5], &device).require_grad();
    let advantages = data(vec![1.0, -1.0, -1.0, 1.0, 2.0], [1, 5], &device);
    let loss = clipped_policy(ratio.clone(), advantages, 0.8, 1.2);
    let grad = ratio
        .grad(&loss.clone().sum().backward())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(
        grad,
        [0.0, 0.0, 1.0, -1.0, -2.0],
        "only the correct sign-dependent branches clip the gradient"
    );
    let value = loss.into_data().try_to_vec::<f32>().unwrap();
    for (&a, b) in value.iter().zip([-1.2, 0.8, 1.5, -0.5, -2.0]) {
        near(a.into(), b, 1e-7, "clipped objective value");
    }
    let delta = [-10.0_f32, -0.001, 0.0, 0.001, 0.2, 3.0];
    let kl = reference_kl(data(delta.to_vec(), [1, 6], &device))
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    for (x, got) in delta.into_iter().zip(kl) {
        let x = f64::from(x);
        assert!(got >= 0.0, "pointwise K3 must be nonnegative");
        near(
            got.into(),
            x.exp_m1() - x,
            2e-6,
            "stable reference estimator",
        );
    }
}

#[test]
fn completion_weighting_masks_prompt_and_padding_gradients() {
    let device = Device::flex().autodiff();
    let shape = [2, 3];
    let current = data(vec![0.0; 6], shape, &device).require_grad();
    let valid = Tensor::from_data(
        TensorData::new(vec![false, true, true, false, true, false], shape),
        &device,
    );
    let epoch = EpochTensors {
        old: data(vec![0.0; 6], shape, &device),
        reference: data(vec![0.0; 6], shape, &device),
        weight: data(vec![0.0, 0.5, 0.5, 0.0, 1.0, 0.0], shape, &device),
        advantage: data(vec![0.0, 1.0, 1.0, 0.0, -1.0, 0.0], shape, &device),
        valid,
    };
    let (metrics, sum) = epoch
        .objective(current.clone(), GrpoConfig::default(), 2)
        .unwrap();
    near(
        metrics.mean_ratio,
        1.0,
        1e-7,
        "ratio is one at the behaviour policy",
    );
    near(
        metrics.policy_loss,
        0.0,
        1e-7,
        "each completion has equal weight despite different lengths",
    );
    let grads = current
        .grad(&sum.backward())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(
        grads,
        [0.0, -0.5, -0.5, 0.0, 1.0, 0.0],
        "only action positions receive a length-normalised gradient"
    );
}

#[test]
fn categorical_likelihoods_use_all_logits_and_replay_seed() {
    let logits = [2.0, 0.0, -0.7];
    let normalizer = 2.0f64.exp() + 1.0 + (-0.7f32 as f64).exp();
    let mut a = ChaCha20Rng::seed_from_u64(32);
    let mut b = a.clone();
    let mut seen = [false; 3];
    for _ in 0..128 {
        let draw = categorical(&logits, &mut a).unwrap();
        assert_eq!(
            draw,
            categorical(&logits, &mut b).unwrap(),
            "seed must replay every categorical draw"
        );
        let id = usize::from(draw.0);
        seen[id] = true;
        near(
            draw.1,
            f64::from(logits[id]) - normalizer.ln(),
            1e-12,
            "recorded logp under full categorical",
        );
    }
    assert!(
        seen.into_iter().all(|sampled| sampled),
        "full categorical must not truncate low-probability actions"
    );
}

#[test]
fn story_reward_rejects_stuffing_and_invalid_text() {
    let rubric = StoryReward {
        character: "Mira".into(),
        min_words: 4,
        max_words: 10,
        ending: "The bridge held.".into(),
    };
    assert_eq!(
        rubric.score("Mira jumped. The bridge held.").total(),
        1.0,
        "valid completion satisfies all four real checks"
    );
    for bad in [
        "",
        "Mira Mira. The bridge held.",
        "Mira zero zero zero. The bridge held.",
        "Mira\u{200b} jumped. The bridge held.",
        "Mira jumped near a very wide quiet river. The bridge held.",
    ] {
        assert_eq!(
            rubric.score(bad).total(),
            0.0,
            "reject invalid or stuffed completion {bad:?}"
        );
    }
    assert!(
        !rubric.score("Mirable jumped. The bridge held.").character,
        "substring must not satisfy a named character constraint"
    );
    assert!(
        !rubric.score("Mira found xThe bridge held.").ending,
        "literal ending must start at a word boundary"
    );
}

// A real decoder with a deliberately learnable alphabet, not an action oracle.
// Zero residual outputs preserve a constant embedding. The output head puts
// most, but not all, probability on a few letters, space and punctuation.
fn controlled_model(device: &Device) -> Model {
    #[derive(Default)]
    struct Weights(String);
    impl ModuleMapper for Weights {
        fn enter_module(&mut self, name: &str, _: &str) {
            if !self.0.is_empty() {
                self.0.push('.');
            }
            self.0.push_str(name);
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.0.truncate(self.0.rfind('.').unwrap_or(0));
        }
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let shape = param.val().dims();
            let value = param.val();
            let dev = value.device();
            let mut weights = vec![0.0f32; shape.iter().product::<usize>()];
            if self.0 == "token_embd" {
                for row in weights.as_chunks_mut::<8>().0 {
                    row[0] = 1.0;
                }
            } else if self.0 == "output" {
                for (id, row) in weights.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    row[0] = match id as u8 {
                        b'A' | b'B' | b'a' | b'b' | b'.' => 1.0,
                        b' ' => 1.4,
                        _ => -3.0,
                    };
                }
            } else if !self.0.ends_with("attn_output") && !self.0.ends_with("ffn_down") {
                return param;
            }
            param.map(|_| Tensor::from_data(TensorData::new(weights, shape), &dev).require_grad())
        }
    }
    model(7, 1, device).map(&mut Weights::default())
}

#[test]
fn real_rollout_replays_and_a_policy_update_improves_same_group() {
    let device = Device::flex().autodiff();
    let token = tokenizer();
    let base = controlled_model(&device);
    let mut optimisation = optimiser();
    optimisation.adamw.rate.peak_lr = 0.003;
    let recipe = GrpoConfig {
        group_size: 12,
        max_new_tokens: 8,
        rollout_epochs: 2,
        kl_coefficient: 0.01,
        ..GrpoConfig::default()
    };
    let prompt = StoryPrompt {
        id: "local-a".into(),
        split: Split::Train,
        prompt: "Name A and end with B.".into(),
        reward: StoryReward {
            character: "A".into(),
            min_words: 2,
            max_words: 8,
            ending: "B.".into(),
        },
    };
    let mut trainer = GrpoTrainer::new(base, optimisation, recipe).unwrap();
    let reference = model_fingerprint(&trainer.reference).unwrap();
    let sample = trainer
        .rollout(&token, &prompt, 42)
        .unwrap()
        .audit()
        .completions
        .clone();
    let mut rollout = trainer.rollout(&token, &prompt, 42).unwrap();
    assert_eq!(
        &sample,
        &rollout.audit().completions,
        "seed and behaviour model must replay sampled actions and likelihoods"
    );
    assert!(
        !rollout.audit().zero_variance,
        "controlled categorical decoder must generate diverse real rewards"
    );
    let first = rollout.step(1.0).unwrap();
    near(
        first.metrics.mean_ratio,
        1.0,
        2e-5,
        "frozen cache behaviour agrees with initial full-prefix policy",
    );
    near(
        first.metrics.kl,
        0.0,
        1e-7,
        "reference equals initial policy",
    );
    assert!(
        first.update.unwrap().update_l2 > 0.0,
        "reward gradient must update real decoder weights"
    );
    let second = rollout.step(1.0).unwrap();
    assert!(
        second.metrics.policy_loss < first.metrics.policy_loss,
        "the real update must improve the frozen group's clipped objective"
    );
    assert_eq!(
        &sample,
        &rollout.audit().completions,
        "old logp, reference logp and rewards must stay frozen across updates"
    );
    assert!(
        rollout.step(1.0).is_err(),
        "cannot reuse a rollout beyond its epoch limit"
    );
    assert_eq!(
        model_fingerprint(&trainer.reference).unwrap(),
        reference,
        "the reference must not change after multiple policy updates"
    );
}

#[test]
fn zero_variance_without_kl_reports_no_optimizer_update() {
    let device = Device::flex().autodiff();
    let token = tokenizer();
    let base = controlled_model(&device);
    let mut trainer = GrpoTrainer::new(
        base,
        optimiser(),
        GrpoConfig {
            max_new_tokens: 1,
            kl_coefficient: 0.0,
            ..GrpoConfig::default()
        },
    )
    .unwrap();
    let prompt = StoryPrompt {
        id: "constant".into(),
        split: Split::Train,
        prompt: "Name A.".into(),
        reward: StoryReward {
            character: "A".into(),
            min_words: 2,
            max_words: 8,
            ending: "B.".into(),
        },
    };
    let mut rollout = trainer.rollout(&token, &prompt, 42).unwrap();
    assert!(
        rollout.audit().zero_variance,
        "one-byte outputs cannot satisfy even the minimum English story constraints"
    );
    assert!(
        rollout.step(1.0).unwrap().update.is_none(),
        "zero reward advantage and disabled KL must not advance AdamW"
    );
}
