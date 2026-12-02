#![allow(clippy::unwrap_used)]

use super::*;

fn n(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

#[test]
fn tpp_ceil_counts_tied_and_recurrent_parameters_once_and_checks_overflow() {
    let source = include_str!("../../../../configs/micro-loop.toml");
    let model = ModelConfig::from_toml_str(source).unwrap();
    // Use numerator 1 with a denominator above the entire model size. The
    // exact positive fraction rounds to 1, whereas integer truncation gives 0.
    let plan = TppPlan {
        numerator: n(1),
        denominator: n(u64::MAX),
        basis: ParameterBasis::UniqueActive,
    };
    let target = plan.project(&model).unwrap();
    assert_eq!(
        target.unique_active,
        Some(target.unique_trainable),
        "recurrence reuses all unique weights"
    );
    assert_eq!(
        target.physical_layers, 4,
        "distinct blocks in the configured Loop"
    );
    assert_eq!(
        target.maximum_logical_depth, 8,
        "one prelude, three two-block repeats, one coda"
    );
    assert_eq!(
        target.target_valid_tokens,
        TokenCount::new(1),
        "round toward meeting the target"
    );
    assert!(
        target.observe(TokenCount::new(1)).matched,
        "exact integer coordinate"
    );
    assert!(
        !target.observe(TokenCount::ZERO).matched,
        "budget stop below target is not a match"
    );
    assert!(
        !target.observe(TokenCount::new(2)).matched,
        "above the exact target is not aligned either"
    );
    let extreme = TppPlan {
        numerator: n(u64::MAX),
        denominator: n(1),
        ..plan
    };
    assert!(
        matches!(extreme.project(&model), Err(PlanError::Overflow)),
        "do not saturate a target that cannot fit"
    );
    let mut native = serde_json::to_value(model).unwrap();
    native["ngram_memory"] = "hashed".into();
    native["ngram"] = serde_json::json!({"orders":[2], "buckets":[8], "width":4});
    let sparse = ModelConfig::from_json_value(native).unwrap();
    assert!(
        matches!(plan.project(&sparse), Err(PlanError::Activity)),
        "sparse table activity is not a dense denominator"
    );
    let total = TppPlan {
        basis: ParameterBasis::TotalTrainable,
        ..plan
    }
    .project(&sparse)
    .unwrap();
    assert_eq!(
        total.unique_active, None,
        "total-only plan must not claim per-token active count"
    );
    assert!(
        total.unique_trainable > target.unique_trainable,
        "stored n-gram parameters still count in a total-parameter plan"
    );
}

#[test]
fn minimum_horizon_keeps_early_missing_incomparable_and_floating_ties_out_of_ranking() {
    let proof = Sha256Digest::of(b"frozen validation bytes");
    let policy = Sha256Digest::of(b"same tokenizer and fresh origin");
    let plan = ScreeningPlan {
        axis: ScreeningAxis::ValidTokens,
        target: n(400),
        tolerance: 10,
        warmup_steps: 3,
        stable_steps: n(2),
        validation_sha256: proof,
        resource_sha256: policy,
        survivors: n(1),
        tie_margin_bpb: 0.125,
        candidate_cap: MicroEuros::new(30).unwrap(),
        confirmation_budget: MicroEuros::new(20).unwrap(),
    };
    let observation =
        |id, step, resource, validation_bpb, validation_sha256| ScreeningObservation {
            run_id: Uuid::from_u128(id),
            step: OptimizerStep::new(step),
            resource,
            validation_bpb,
            validation_sha256,
            resource_sha256: policy,
        };
    let observations = [
        observation(1, 4, Some(400), Some(0.5), proof),
        observation(2, 5, Some(400), None, proof),
        observation(3, 5, Some(389), Some(1.0), proof),
        observation(
            4,
            5,
            Some(400),
            Some(1.25),
            Sha256Digest::of(b"wrong held-out text"),
        ),
        observation(5, 5, Some(390), Some(2.0), proof),
        observation(6, 6, Some(410), Some(2.125), proof),
        observation(7, 7, Some(400), Some(2.25), proof),
    ];
    let enough = MicroEuros::new(230).unwrap();
    assert!(
        matches!(
            plan.decide(&observations, MicroEuros::new(229).unwrap()),
            Err(PlanError::Budget)
        ),
        "candidate allowance must not raid confirmation budget"
    );
    let dispositions = plan.decide(&observations, enough).unwrap();
    let result: Vec<_> = dispositions.iter().map(|(_, decision)| *decision).collect();
    assert_eq!(
        result,
        [
            Disposition::Inconclusive {
                reason: Inconclusive::BeforeHorizon
            },
            Disposition::Inconclusive {
                reason: Inconclusive::MissingEvidence
            },
            Disposition::Inconclusive {
                reason: Inconclusive::Incomparable
            },
            Disposition::Inconclusive {
                reason: Inconclusive::Incomparable
            },
            Disposition::Retain { observed_bpb: 2.0 },
            Disposition::Retain {
                observed_bpb: 2.125
            },
            Disposition::Eliminate {
                observed_bpb: 2.25,
                cutoff_bpb: 2.0,
                margin_bpb: 0.125
            },
        ],
        "only comparable post-horizon scores beyond the margin can eliminate"
    );
    assert_eq!(
        dispositions[0].0, observations[0].run_id,
        "retain an auditable record of early candidates"
    );
}
