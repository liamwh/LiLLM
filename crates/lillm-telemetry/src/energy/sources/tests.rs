#![allow(clippy::unwrap_used, clippy::expect_used)]

use serde_json::json;
use uuid::Uuid;

use super::*;
use crate::ledger::{Approval, NewApproval, Owner};

fn ts(value: &str) -> Timestamp {
    value.parse().unwrap()
}

#[test]
fn file_feed_checks_freshness_units_and_latches_a_reset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wall.json");
    let begin = Instant::now();
    let feed = FileFeedSource::new(&path, Duration::from_secs(2)).unwrap();
    let write = |document: serde_json::Value| std::fs::write(&path, document.to_string()).unwrap();
    let t0 = ts("2026-01-01T00:00:00Z");
    let t1 = ts("2026-01-01T00:00:01Z");
    let t2 = ts("2026-01-01T00:00:02Z");
    let t3 = ts("2026-01-01T00:00:03Z");
    let read = |at, elapsed| feed.read_at(at, begin + Duration::from_secs(elapsed));
    assert!(matches!(read(t0, 0), Err(EnergyError::Unavailable(_))));
    for invalid in [
        json!({"unit":"kWh", "cumulative_wh":1, "timestamp":t0}),
        json!({"unit":"J", "cumulative_wh":1, "timestamp":t0}),
        json!({"unit":"J", "cumulative_joules":0, "timestamp":t0}),
        json!({"unit":"Wh", "cumulative_wh":-1, "timestamp":t0}),
        json!({"unit":"J", "cumulative_joules":1, "cumulative_wh":1, "timestamp":t0}),
        json!({"unit":"J", "cumulative_joules":1, "timestamp":t1}),
    ] {
        write(invalid);
        assert!(matches!(read(t0, 0), Err(EnergyError::Invalid(_))));
    }
    std::fs::write(
        &path,
        r#"{"cumulative_wh":NaN,"unit":"Wh","timestamp":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
    assert!(matches!(read(t0, 0), Err(EnergyError::Invalid(_))));
    write(json!({"unit":"Wh", "cumulative_wh":1.25, "timestamp":t0, "max_age_ms":500}));
    assert!(matches!(
        read(t1, 1),
        Err(EnergyError::Stale { age_ms: 1000 })
    ));
    let first = read(t0, 0).unwrap();
    assert_eq!(first.cumulative_joules, 4500);
    assert_eq!(first.quality, Quality::Measured);
    assert_eq!(
        feed.read_at(t0, begin + Duration::from_millis(100))
            .unwrap()
            .monotonic,
        first.monotonic
    );
    write(json!({"unit":"Wh", "cumulative_wh":1.5, "timestamp":t1, "max_age_ms":9000}));
    assert_eq!(read(t1, 1).unwrap().cumulative_joules, 5400);
    assert!(matches!(
        feed.read_at(
            ts("2026-01-01T00:00:03.001Z"),
            begin + Duration::from_secs(4)
        ),
        Err(EnergyError::Stale { age_ms: 2001 })
    ));
    write(json!({"unit":"Wh", "cumulative_wh":1.49, "timestamp":t2}));
    assert!(matches!(read(t2, 2), Err(EnergyError::Invalid(_))));
    write(json!({"unit":"Wh", "cumulative_wh":2, "timestamp":t3}));
    assert!(matches!(read(t3, 3), Err(EnergyError::Invalid(_))));
}

#[test]
fn fractional_wh_interval_covers_rounding_and_zero_is_a_reset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wall.json");
    let feed = FileFeedSource::new(&path, Duration::from_secs(2)).unwrap();
    let origin = Instant::now();
    let mut readings = (0..4).map(|offset| {
        let timestamp = Timestamp::from_second(1_800_000_000 + offset).unwrap();
        (timestamp, origin + Duration::from_secs(offset as u64))
    });
    let read = |(timestamp, monotonic), wh| {
        std::fs::write(
            &path,
            json!({
                "cumulative_wh": wh, "unit": "Wh", "timestamp": timestamp,
            })
            .to_string(),
        )
        .unwrap();
        feed.read_at(timestamp, monotonic)
    };
    let initial = read(readings.next().unwrap(), 10.001).unwrap();
    let end = read(readings.next().unwrap(), 10.003).unwrap();
    let delta = feed.interval_joules(initial, end).unwrap();
    assert!(delta >= 8); // (10.003 - 10.001) Wh = 7.2 J.
    assert!(matches!(
        read(readings.next().unwrap(), 0.0),
        Err(EnergyError::Invalid(_))
    ));
    assert!(matches!(
        read(readings.next().unwrap(), 20.0),
        Err(EnergyError::Invalid(_))
    ));
}

#[test]
fn joule_feed_rejects_timestamp_and_unit_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("energy.json");
    let one = ts("2026-01-01T00:00:01Z");
    let two = ts("2026-01-01T00:00:02Z");
    let begin = Instant::now();
    for bad in [
        json!({"cumulative_joules":13, "unit":"J", "timestamp":one}),
        json!({"cumulative_wh":15, "unit":"Wh", "timestamp":two}),
    ] {
        let feed = FileFeedSource::new(&path, Duration::from_secs(3)).unwrap();
        std::fs::write(
            &path,
            json!({"cumulative_joules":12, "unit":"J", "timestamp":two}).to_string(),
        )
        .unwrap();
        assert_eq!(feed.read_at(two, begin).unwrap().cumulative_joules, 12);
        std::fs::write(&path, bad.to_string()).unwrap();
        assert!(matches!(
            feed.read_at(two, begin + Duration::from_secs(1)),
            Err(EnergyError::Invalid(_))
        ));
    }
}

#[test]
fn fake_source_only_advances_explicitly() {
    let instant = Instant::now();
    let origin = ts("2026-01-01T00:00:00Z");
    let source = FakeSource::with_origin(120, instant, origin).unwrap();
    assert!(source.is_fixture());
    assert_eq!(source.read().unwrap().cumulative_joules, 0);
    source.clone().advance(Duration::from_millis(1125)).unwrap();
    let reading = source.read().unwrap();
    assert_eq!(reading.monotonic, instant + Duration::from_millis(1125));
    assert_eq!(reading.utc, ts("2026-01-01T00:00:01.125Z"));
    assert_eq!(reading.cumulative_joules, 135);
    approx::assert_abs_diff_eq!(
        reading.monotonic.duration_since(instant).as_secs_f64(),
        1.125
    );
    assert_eq!(source.read().unwrap(), reading);
}

#[test]
fn bound_requires_matching_current_approval_and_never_looks_measured() {
    let mut approval = Approval {
        id: Uuid::now_v7(),
        revoked_at: None,
        terms: NewApproval {
            source_kind: EnergySourceKind::WallMeterFeed,
            tariff_micro_eur_per_kwh: 300_000,
            bound_watts_milli: None,
            approved_by: Owner::new("owner").unwrap(),
            provenance: json!("verified whole-host maximum"),
            valid_from: ts("2000-01-01T00:00:00Z"),
            valid_until: ts("2099-01-01T00:00:00Z"),
            allow_reserve: false,
            is_fixture: false,
        },
    };
    assert!(matches!(
        ConservativeBoundSource::new(&approval),
        Err(EnergyError::ApprovalRequired)
    ));
    approval.terms.source_kind = EnergySourceKind::ConservativeBound;
    approval.terms.bound_watts_milli = Some(0);
    assert!(matches!(
        ConservativeBoundSource::new(&approval),
        Err(EnergyError::ApprovalRequired)
    ));
    approval.terms.bound_watts_milli = Some(450_000);
    let mut bound = ConservativeBoundSource::new(&approval).unwrap();
    bound.instant -= Duration::from_secs(1);
    assert!(bound.read().unwrap().cumulative_joules >= 450);
    assert_eq!(bound.read().unwrap().quality, Quality::Estimated);
    assert_eq!(bound.approval_id(), Some(approval.id));
    approval.revoked_at = Some(Timestamp::now());
    assert!(matches!(
        ConservativeBoundSource::new(&approval),
        Err(EnergyError::ApprovalRequired)
    ));
}
