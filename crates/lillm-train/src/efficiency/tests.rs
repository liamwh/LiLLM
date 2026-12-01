#![allow(clippy::panic, clippy::unwrap_used)]

use approx::assert_abs_diff_eq;

use super::*;

#[test]
fn mfu_uses_dense_peak_and_exposes_over_peak_and_unavailable() {
    let window = Duration::from_millis(250);
    for (mode, peak) in [
        (ComputeMode::Rtx3090Fp32, 35_600_000_000_000),
        (ComputeMode::Rtx3090Bf16Fp32Accumulate, 71_000_000_000_000),
    ] {
        let Mfu::Estimated {
            peak_flops_per_second,
            fraction,
            exceeds_peak,
            ..
        } = mfu(Some((peak as f64) / 8.0), window, mode)
        else {
            panic!("expected a qualified estimate");
        };
        assert_eq!(peak_flops_per_second, peak);
        assert_abs_diff_eq!(fraction, 0.5);
        assert!(!exceeds_peak);
        let Mfu::Estimated {
            fraction,
            exceeds_peak,
            ..
        } = mfu(Some((peak as f64) / 2.0), window, mode)
        else {
            panic!("above-peak estimates must not be discarded");
        };
        assert_abs_diff_eq!(fraction, 2.0);
        assert!(exceeds_peak);
    }
    let mode = ComputeMode::Rtx3090Fp32;
    for (actual, reason) in [
        (
            mfu(Some(1.0), window, ComputeMode::Cpu),
            MfuUnavailable::UnqualifiedPeak,
        ),
        (
            mfu(Some(1.0), window, ComputeMode::Unqualified),
            MfuUnavailable::UnqualifiedPeak,
        ),
        (
            mfu(Some(1.0), Duration::ZERO, mode),
            MfuUnavailable::EmptyWindow,
        ),
        (mfu(None, window, mode), MfuUnavailable::InvalidFlops),
        (
            mfu(Some(f64::NAN), window, mode),
            MfuUnavailable::InvalidFlops,
        ),
    ] {
        assert_eq!(actual, Mfu::Unavailable { reason });
    }
}

fn at(ms: u64) -> Duration {
    Duration::from_millis(ms)
}
fn span(start: u64, end: u64, class: WorkClass) -> Span {
    Span {
        start: at(start),
        end: at(end),
        class,
    }
}

#[test]
fn active_time_counts_failed_work_and_recovery_but_not_pause_or_overlap() {
    use WorkClass::*;
    let mut time = JobTiming::default();
    time.add_attempt(Duration::ZERO, &[], TokenCount::ZERO)
        .unwrap();
    assert_eq!(time.goodput(), None);
    assert_eq!(time.valid_tokens_per_second(), None);
    assert_eq!(
        time.add_attempt(at(1), &[span(0, 1, Paused)], TokenCount::new(1)),
        Err(TimingError::TokensWithoutWork)
    );
    time.add_attempt(
        at(60),
        &[
            span(0, 5, StartupRecovery),
            span(8, 24, Discarded),
            span(24, 44, Paused),
            span(44, 58, Checkpoint),
        ],
        TokenCount::ZERO,
    )
    .unwrap();
    assert_eq!(
        time.goodput(),
        Some(0.0),
        "discarded work never counts as productive"
    );
    assert_eq!(
        time.add_attempt(
            at(30),
            &[span(0, 20, ForwardBackward), span(19, 30, Optimizer)],
            TokenCount::new(2)
        ),
        Err(TimingError::Interval)
    );
    time.add_attempt(
        at(60),
        &[
            span(0, 5, StartupRecovery),
            span(5, 10, Data),
            span(10, 34, ForwardBackward),
            span(34, 40, Optimizer),
            span(40, 50, Evaluation),
            span(50, 55, Averaging),
        ],
        TokenCount::new(20),
    )
    .unwrap();
    assert_eq!(time.elapsed(), at(100));
    assert_eq!(time.classified(Paused), at(20));
    assert_eq!(time.classified(Discarded), at(16));
    assert_eq!(time.classified(StartupRecovery), at(10));
    assert_eq!(time.unclassified(), at(10));
    assert_abs_diff_eq!(time.goodput().unwrap(), 0.3);
    assert_abs_diff_eq!(time.valid_tokens_per_second().unwrap(), 200.0);
}
