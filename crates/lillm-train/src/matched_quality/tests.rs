#![allow(clippy::unwrap_used)]

use approx::assert_abs_diff_eq;

use super::*;

fn basis() -> Basis {
    Basis {
        raw_coverage: Sha256Digest::of(b"same held-out raw byte windows"),
        evaluation_policy: Sha256Digest::of(b"frozen validation, EOS target"),
        starting_checkpoint: None,
        tokenizer: Sha256Digest::of(b"same tokenizer"),
        wall_energy: Some(Sha256Digest::of(b"whole-host wall meter")),
        charged_cost: Some(Sha256Digest::of(b"measured full-host charge")),
    }
}

fn point(step: u64, bpb: f64, x: u64) -> Observation {
    Observation {
        id: EvaluationId {
            attempt_id: Uuid::from_u128(10),
            sequence: step + 1,
        },
        step: OptimizerStep::new(step),
        bpb: Some(bpb),
        gap_before: false,
        resources: Resources {
            valid_tokens: Some(x.into()),
            elapsed_ms: Some(2 * x),
            model_flops: Some((3 * x) as f64),
            wall_joules: Some(Joules::new(4 * x).unwrap()),
            cost_micro_eur: Some(MicroEuros::new((5 * x).try_into().unwrap()).unwrap()),
        },
    }
}

fn run(id: u128, rows: &[Observation], basis: Basis) -> Curve<'_> {
    Curve {
        run_id: Uuid::from_u128(id),
        basis,
        observations: rows,
    }
}

#[test]
fn first_hit_survives_regression_and_all_resource_units_use_same_bracket() {
    let baseline = [
        point(1, 6.0, 20),
        point(2, 4.0, 100),
        point(3, 5.0, 170),
        point(4, 3.0, 200),
    ];
    let candidate = [point(1, 5.5, 10), point(2, 3.5, 50)];
    for (rule, expect) in [
        (CrossingRule::Observed, 2.0),
        (CrossingRule::Linear, 80.0 / 40.0),
    ] {
        let comparison = compare(
            run(1, &baseline, basis()),
            run(2, &candidate, basis()),
            4.5,
            rule,
        )
        .unwrap();
        assert_eq!(
            comparison.observed_overlap_bpb,
            Some([3.5, 5.5]),
            "report the observed shared range"
        );
        for (i, axis) in comparison.axes.iter().enumerate() {
            let scale = (i + 1) as f64;
            let CrossingOutcome::Reached {
                evidence: baseline_hit,
            } = axis.baseline
            else {
                unreachable!("both curves bracketed the target on every resource");
            };
            assert_eq!(
                baseline_hit.reached.sequence, 3,
                "a later improvement must not replace the first crossing"
            );
            assert_eq!(
                baseline_hit.observed_upper,
                100.0 * scale,
                "first sufficient observation"
            );
            assert_eq!(
                baseline_hit.bracket_width,
                Some(80.0 * scale),
                "adjacent width in actual units"
            );
            let (value, gain) = match rule {
                CrossingRule::Observed => (100.0, expect),
                // Baseline 20 + 80*0.75 = 80; candidate 10 + 40*0.5 = 30.
                CrossingRule::Linear => (80.0, 80.0 / 30.0),
            };
            assert_abs_diff_eq!(baseline_hit.value, value * scale, epsilon = 1e-12);
            assert_abs_diff_eq!(axis.efficiency_gain.unwrap(), gain, epsilon = 1e-12);
            assert_abs_diff_eq!(
                axis.savings_fraction.unwrap(),
                1.0 - 1.0 / gain,
                epsilon = 1e-12
            );
        }
    }
}

#[test]
fn first_observed_hit_is_retained_but_linear_rejects_gaps_and_unreached_targets() {
    let mut baseline = [point(1, 5.0, 10), point(2, 4.0, 20), point(3, 3.0, 30)];
    baseline[1].bpb = None;
    let failed = [point(1, 6.0, 10), point(2, 5.0, 20)];
    let calc = |rule| {
        compare(
            run(1, &baseline, basis()),
            run(2, &failed, basis()),
            4.0,
            rule,
        )
        .unwrap()
    };
    let linear = calc(CrossingRule::Linear).axes[0];
    assert_eq!(
        linear.baseline,
        CrossingOutcome::Unavailable {
            reason: Unavailable::MissingBracket
        },
        "failed eval is not skipped for interpolation"
    );
    assert_eq!(
        linear.candidate,
        CrossingOutcome::Unavailable {
            reason: Unavailable::ThresholdNotReached
        },
        "cannot extrapolate a censored run"
    );
    assert_eq!(linear.efficiency_gain, None, "no invented ratio");
    let observed = calc(CrossingRule::Observed).axes[0];
    assert_eq!(
        observed.baseline,
        CrossingOutcome::Reached {
            evidence: Crossing {
                value: 30.0,
                observed_upper: 30.0,
                reached: baseline[2].id,
                previous: Some(baseline[1].id),
                bracket_width: None,
            }
        },
        "the genuine upper bound remains available"
    );

    let skipped = [
        baseline[0],
        Observation {
            gap_before: true,
            ..baseline[2]
        },
    ];
    let report = compare(
        run(1, &skipped, basis()),
        run(2, &failed, basis()),
        4.0,
        CrossingRule::Linear,
    )
    .unwrap();
    assert_eq!(
        report.axes[0].baseline,
        CrossingOutcome::Unavailable {
            reason: Unavailable::MissingBracket
        },
        "consecutive recorded observations are not adjacent across a missing scheduled evaluation"
    );
}

#[test]
fn provenance_is_resource_specific_and_missing_or_invalid_values_stay_absent() {
    let baseline = [point(1, 6.0, 10), point(2, 2.0, 30)];
    let mut candidate = [point(1, 5.0, 0), point(2, 2.0, 10)];
    candidate[0].resources.model_flops = Some(999.0);
    candidate[1].resources.elapsed_ms = None;
    let mut b = basis();
    b.tokenizer = Sha256Digest::of(b"another tokenizer");
    b.charged_cost = Some(Sha256Digest::of(b"conservative bound"));
    let report = compare(
        run(1, &baseline, basis()),
        run(2, &candidate, b),
        3.0,
        CrossingRule::Observed,
    )
    .unwrap();
    for (axis, reason) in [
        (0, Unavailable::IncompatibleResource),
        (1, Unavailable::MissingResource),
        (2, Unavailable::InvalidResource),
        (4, Unavailable::IncompatibleResource),
    ] {
        assert_eq!(
            report.axes[axis].candidate,
            CrossingOutcome::Unavailable { reason },
            "bad resource axis {axis} is censored"
        );
    }
    assert_eq!(
        report.axes[3].efficiency_gain,
        Some(3.0),
        "matched wall readings remain comparable"
    );
    b.raw_coverage = Sha256Digest::of(b"different ordered corpus bytes");
    let mismatch = compare(
        run(1, &baseline, basis()),
        run(2, &candidate, b),
        3.0,
        CrossingRule::Observed,
    )
    .unwrap();
    assert!(
        mismatch.axes.iter().all(|axis| axis.candidate
            == CrossingOutcome::Unavailable {
                reason: Unavailable::IncompatibleEvaluation
            }),
        "raw coverage mismatch invalidates every axis"
    );
    let zero = compare(
        run(1, &baseline, basis()),
        run(2, &candidate[..1], basis()),
        5.0,
        CrossingRule::Observed,
    )
    .unwrap();
    assert_eq!(
        zero.axes[0].candidate,
        CrossingOutcome::Unavailable {
            reason: Unavailable::NonpositiveCrossing
        },
        "zero cannot be used as a divisor"
    );
}
