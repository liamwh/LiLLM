#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;

fn sample(ms: u64, counter: Option<u64>, power: Option<u32>) -> HardwareSample {
    let mut reading = HardwareSample::unavailable(Timestamp::UNIX_EPOCH, ms, "GPU-fixture");
    reading.energy_counter_j = counter;
    reading.power_mw = power;
    reading.quality = Quality::Measured;
    reading
}

fn gpu(script: impl IntoIterator<Item = FakeSample>) -> FakeGpu {
    FakeGpu::new(
        GpuInfo {
            uuid: "GPU-fixture".to_owned(),
            name: Some("scripted board".to_owned()),
            vram_total_bytes: None,
            driver_version: None,
            nvml_version: None,
            capabilities: GpuCapabilities {
                energy_counter: true,
                power_mw: true,
                ..Default::default()
            },
        },
        script,
    )
}

fn known(samples: Vec<HardwareSample>) -> BoardEnergy {
    let probe = gpu(samples.into_iter().map(FakeSample::from));
    let mut harvested = Vec::new();
    while let Some(sample) = probe.sample().unwrap() {
        harvested.push(sample);
    }
    probe.integrate(&harvested)
}

#[test]
fn prefers_observed_counters_to_reported_power() {
    let result = known(vec![
        sample(0, Some(1000), Some(1)),
        sample(900, Some(1110), Some(1)),
        sample(2000, Some(1240), Some(1)),
    ]);
    assert_eq!(result.joules, 240);
    assert_eq!(result.gaps, 0);
    assert!(!result.is_estimate);
    approx::assert_abs_diff_eq!(result.coverage_pct, 100.0);
}

#[test]
fn real_elapsed_time_weights_trapezoids_when_counters_are_missing() {
    let result = known(vec![
        sample(0, None, Some(100_000)),
        sample(500, Some(400), Some(200_000)),
        sample(2000, None, Some(400_000)),
    ]);
    // 0.5s × 150W + 1.5s × 300W = 525 joules.
    assert_eq!(result.joules, 525);
    assert_eq!(result.gaps, 0);
    assert!(result.is_estimate);
    approx::assert_abs_diff_eq!(result.coverage_pct, 100.0);
    let fractions = known(vec![
        sample(0, None, Some(600)),
        sample(1000, None, Some(600)),
        sample(2000, None, Some(600)),
    ]);
    assert_eq!(fractions.joules, 1);
}

#[test]
fn reset_missing_stale_and_outage_intervals_never_bridge() {
    let reset = known(vec![
        sample(0, Some(1_000), Some(200_000)),
        sample(1000, Some(25), Some(200_000)),
        sample(2000, Some(75), Some(200_000)),
    ]);
    assert_eq!((reset.joules, reset.gaps, reset.is_estimate), (50, 1, true));
    approx::assert_abs_diff_eq!(reset.coverage_pct, 50.0);

    let missing = known(vec![
        sample(0, None, Some(200_000)),
        sample(1000, None, None),
        sample(2000, None, Some(200_000)),
        sample(3000, None, Some(200_000)),
    ]);
    assert_eq!((missing.joules, missing.gaps), (200, 2));
    approx::assert_abs_diff_eq!(missing.coverage_pct, 100.0 / 3.0, epsilon = 0.0001);

    let mut stale = sample(5500, Some(700), None);
    stale.stale = true;
    let result = known(vec![
        sample(0, Some(0), None),
        sample(4000, Some(500), None),
        sample(5000, Some(600), None),
        stale,
        sample(6000, Some(800), None),
    ]);
    assert_eq!((result.joules, result.gaps), (100, 3));
    approx::assert_abs_diff_eq!(result.coverage_pct, 100.0 / 6.0, epsilon = 0.0001);

    let probe = gpu([
        sample(0, Some(0), None).into(),
        FakeSample::Missing,
        FakeSample::Outage("driver disappeared".to_owned()),
        sample(1000, Some(200), None).into(),
        sample(2000, Some(300), None).into(),
        sample(3000, Some(400), None).into(),
    ]);
    let start = probe.sample().unwrap().unwrap();
    assert!(probe.sample().unwrap().is_none());
    assert!(matches!(
        probe.sample(),
        Err(TelemetryError::Unavailable(_))
    ));
    let recovered = probe.sample().unwrap().unwrap();
    let result = probe.integrate(&[
        start,
        // Even when a caller retains only successful observations, the probe
        // marks recovery as discontinuous instead of bridging the outage.
        recovered,
        probe.sample().unwrap().unwrap(),
        probe.sample().unwrap().unwrap(),
    ]);
    assert_eq!((result.joules, result.gaps), (100, 2));
    approx::assert_abs_diff_eq!(result.coverage_pct, 100.0 / 3.0, epsilon = 0.0001);
}

#[test]
fn a_foreign_device_or_non_monotonic_time_is_a_discontinuity() {
    let mut other = sample(1000, Some(100), None);
    other.gpu_uuid = "GPU-other".to_owned();
    let result = known(vec![
        sample(0, Some(0), None),
        other,
        sample(1000, Some(120), None),
        sample(2000, Some(140), None),
    ]);
    assert_eq!((result.joules, result.gaps), (20, 2));
    approx::assert_abs_diff_eq!(result.coverage_pct, 50.0);
}

#[test]
fn sampler_does_not_integrate_across_explicit_outage() {
    let (send, receive) = mpsc::channel();
    let probe = gpu([
        sample(0, Some(500), None).into(),
        FakeSample::Outage("lost".to_owned()),
        sample(1000, Some(515), None).into(),
    ]);
    let sampler = GpuSampler::spawn(probe, Duration::from_millis(5), move |message| {
        let _ = send.send(message);
    })
    .unwrap();
    assert!(
        receive
            .recv_timeout(Duration::from_secs(3))
            .unwrap()
            .unwrap()
            .unwrap()
            .energy_delta_j
            .is_none()
    );
    assert!(
        receive
            .recv_timeout(Duration::from_secs(3))
            .unwrap()
            .is_err()
    );
    let after_outage = receive
        .recv_timeout(Duration::from_secs(3))
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(after_outage.stale);
    assert!(after_outage.energy_delta_j.is_none());
    sampler.stop().unwrap();
}
