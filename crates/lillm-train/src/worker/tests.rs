#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use jiff::Timestamp;
use lillm_registry::specs::{DeviceSelection, JobEnvelope, JobSpec};
use lillm_registry::{Db, EnqueueOutcome, JobKind, JobStatus, NewJob};
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::ledger::{EntryReason, Ledger, NewApproval, Owner, Page};
use serde_json::json;
use tokio::time::{sleep, timeout};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{WorkerConfig, WorkerError, WorkerTiming, run_child, supervise};

mod receipts;

const MODE: &str = "LILLM_WORKER_CPU_FIXTURE";
const TEST: &str = "worker::tests::fixture_entry";
/// Fixture databases never use the reserved production file name.
const DATABASE: &str = "worker-fixture.sqlite3";
const TIMEOUT: Duration = Duration::from_secs(8);
const RENEWALS: usize = 4;

fn command(mode: &str) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", TEST, "--nocapture"])
        .env(MODE, mode);
    command
}

fn config(home: &Path, mode: &str) -> WorkerConfig {
    WorkerConfig::new(home.to_owned(), command(mode), false)
        .with_database_path(home.join(DATABASE))
        .with_job_kinds(vec![JobKind::Qualify])
        .with_timing(WorkerTiming {
            poll: Duration::from_millis(100),
            heartbeat_ttl: Duration::from_millis(450),
            max_step: Duration::from_secs(2),
            max_runtime: Duration::from_secs(4),
            shutdown: Duration::from_millis(300),
        })
}

async fn setup(approve: bool) -> (tempfile::TempDir, Db, Ledger, Uuid) {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join(DATABASE);
    let ledger = Ledger::open_fixture(&path).await.unwrap();
    let db = Db::open(&path).await.unwrap();
    if approve {
        let now = Timestamp::now().as_nanosecond();
        ledger
            .record_approval(NewApproval {
                source_kind: EnergySourceKind::ConservativeBound,
                tariff_micro_eur_per_kwh: 600_000,
                bound_watts_milli: Some(1_000_000),
                approved_by: Owner::new("isolated fixture").unwrap(),
                provenance: json!({"fixture": "bounded CPU test only"}),
                valid_from: Timestamp::from_nanosecond(now - 1_000_000_000).unwrap(),
                valid_until: Timestamp::from_nanosecond(now + 60_000_000_000).unwrap(),
                allow_reserve: false,
                is_fixture: true,
            })
            .await
            .unwrap();
    }
    let spec = JobEnvelope::new(
        JobSpec::Qualify {
            run_id: None,
            suites: vec![],
        },
        DeviceSelection::Cpu,
        None,
    );
    let outcome = db
        .jobs()
        .enqueue(NewJob {
            kind: JobKind::Qualify,
            run_id: None,
            payload: serde_json::to_value(spec).unwrap(),
            priority: 0,
            idempotency_key: None,
            max_cost_micro_eur: None,
        })
        .await
        .unwrap();
    let EnqueueOutcome::Created(job) = outcome else {
        panic!("a new fixture should enqueue one job");
    };
    (home, db, ledger, job.id)
}

#[tokio::test]
async fn fixture_entry() {
    let Ok(mode) = std::env::var(MODE) else {
        return;
    };
    if mode == "parent" {
        let home = std::env::var_os("LILLM_FIXTURE_HOME").expect("fixture parent requires a home");
        let home = Path::new(&home);
        let db_path = home.join(DATABASE);
        let db = Db::open(&db_path).await.unwrap();
        let ledger = Ledger::open_fixture(&db_path).await.unwrap();
        let result = supervise(&db, &ledger, config(home, "hang"), CancellationToken::new()).await;
        assert!(result.is_ok(), "fixture parent supervise: {result:?}");
        return;
    }
    if mode == "helper" {
        let home = std::env::var_os("LILLM_FIXTURE_HOME").expect("fixture helper requires a home");
        std::thread::sleep(Duration::from_secs(3));
        std::fs::write(Path::new(&home).join("escaped"), b"helper survived").unwrap();
        return;
    }
    if mode == "empty" {
        return;
    }
    let result = run_child(move |mut context| async move {
        let helper = if mode == "hang" {
            Some(
                command("helper")
                    .env("LILLM_FIXTURE_HOME", context.home())
                    .spawn()?,
            )
        } else {
            None
        };
        std::fs::write(
            context.home().join("started"),
            std::process::id().to_string(),
        )?;
        match mode.as_str() {
            "two_steps" => {
                for _ in 0..RENEWALS {
                    context.authorize_step()?;
                }
                std::fs::write(
                    context.home().join("second"),
                    context.reservation_id().to_string(),
                )?;
            }
            "cooperate" => {
                context.cancellation_token().cancelled().await;
                std::fs::write(
                    context.home().join("checkpoint"),
                    b"last complete checkpoint",
                )?;
            }
            "hang" => {
                if let Some(mut helper) = helper {
                    helper.wait()?;
                }
            }
            _ => panic!("unknown fixture mode"),
        }
        Ok(())
    })
    .await;
    assert!(result.is_ok(), "fixture run_child: {result:?}");
}

async fn until_status(db: &Db, id: Uuid, expected: JobStatus) {
    timeout(TIMEOUT, async {
        loop {
            let job = db
                .jobs()
                .get(id)
                .await
                .unwrap()
                .expect("job should be durable");
            if job.status == expected {
                return;
            }
            assert!(
                !job.status.is_finished(),
                "expected {expected:?}; reached {:?} instead: {:?}",
                job.status,
                job.error_json
            );
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("job failed to reach its expected status");
}

async fn wait_started(home: &Path) {
    timeout(TIMEOUT, async {
        while !home.join("started").is_file() {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("fixture child never acquired its work permit");
}

#[tokio::test]
async fn real_child_settles_before_releasing() {
    let (home, db, ledger, job) = setup(true).await;
    let stop = CancellationToken::new();
    // Four renewals cannot fit if every NEXT waits for the one-second poll.
    let config = config(home.path(), "two_steps").with_timing(WorkerTiming {
        poll: Duration::from_secs(1),
        heartbeat_ttl: Duration::from_secs(4),
        max_step: Duration::from_secs(2),
        max_runtime: Duration::from_secs(4),
        shutdown: Duration::from_secs(1),
    });
    let observe = async {
        until_status(&db, job, JobStatus::Completed).await;
        stop.cancel();
    };
    let result = tokio::try_join!(supervise(&db, &ledger, config, stop.clone()), async {
        observe.await;
        Ok(())
    },);
    assert!(result.is_ok(), "two-step supervise: {result:?}");
    let reservation = ledger.reservation_for_job(job).await.unwrap();
    assert_eq!(
        std::fs::read_to_string(home.path().join("second")).unwrap(),
        reservation.id.to_string(),
        "second unit should use the granted durable reservation"
    );
    let state = ledger.status().await.unwrap();
    assert!(
        state.is_fixture && state.held_micro_eur == 0 && state.charged_micro_eur > 0,
        "completed fixture must book a charge and release the verified remainder: {state:?}"
    );
    let history = ledger.history(Page::default()).await.unwrap();
    let reasons: Vec<_> = history
        .iter()
        .filter(|entry| entry.job_id == Some(job))
        .map(|entry| entry.reason)
        .collect();
    let expected: Vec<_> = std::iter::once(EntryReason::Reservation)
        .chain(std::iter::repeat_n(EntryReason::Charge, RENEWALS + 1))
        .chain(std::iter::once(EntryReason::Release))
        .collect();
    assert_eq!(
        reasons, expected,
        "renew within the lifetime limit, settle each unit, then release after shutdown"
    );
}

#[tokio::test]
async fn no_approval_never_spawns_or_claims() {
    let (home, db, ledger, job) = setup(false).await;
    let stop = CancellationToken::new();
    let observe = async {
        timeout(TIMEOUT, async {
            while db
                .registry()
                .list_workers(lillm_registry::Page::default())
                .await
                .unwrap()
                .is_empty()
            {
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("worker must publish its heartbeat without approval");
        let row = db.jobs().get(job).await.unwrap().unwrap();
        assert_eq!(
            row.status,
            JobStatus::Queued,
            "lack of approval must not consume the attempt"
        );
        assert!(
            !home.path().join("started").exists(),
            "unauthorised child must not execute"
        );
        stop.cancel();
    };
    let (result, ()) = tokio::join!(
        supervise(&db, &ledger, config(home.path(), "hang"), stop.clone()),
        observe
    );
    result.expect("unapproved worker should stop without claiming");
}

#[tokio::test]
async fn exited_zero_without_protocol_success_is_failure() {
    let (home, db, ledger, job) = setup(true).await;
    let stop = CancellationToken::new();
    let observe = async {
        until_status(&db, job, JobStatus::Failed).await;
        stop.cancel();
    };
    let (result, ()) = tokio::join!(
        supervise(&db, &ledger, config(home.path(), "empty"), stop.clone()),
        observe
    );
    result.expect("protocol failure should not stop the queue");
    assert_eq!(
        ledger.status().await.unwrap().held_micro_eur,
        0,
        "verified process exit should settle startup overhead"
    );
}

#[tokio::test]
async fn requested_cancel_allows_checkpoint_then_reaps_and_settles() {
    let (home, db, ledger, job) = setup(true).await;
    let stop = CancellationToken::new();
    let observe = async {
        wait_started(home.path()).await;
        db.jobs()
            .request_cancel(job, "fixture cancellation")
            .await
            .unwrap();
        until_status(&db, job, JobStatus::Cancelled).await;
        stop.cancel();
    };
    let result = tokio::try_join!(
        supervise(&db, &ledger, config(home.path(), "cooperate"), stop.clone()),
        async {
            observe.await;
            Ok(())
        },
    );
    assert!(result.is_ok(), "cancellation supervise: {result:?}");
    assert!(
        home.path().join("checkpoint").is_file(),
        "child should checkpoint before the stop grace expires"
    );
    assert_eq!(
        ledger.status().await.unwrap().held_micro_eur,
        0,
        "verified cancellation must settle shutdown"
    );
}

#[tokio::test]
async fn dead_supervisor_cannot_orphan_compute_or_replay_attempt() {
    let (home, db, ledger, job) = setup(true).await;
    let mut parent = tokio::process::Command::from(command("parent"));
    let mut parent = parent
        .env("LILLM_FIXTURE_HOME", home.path())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    wait_started(home.path()).await;
    assert!(
        super::process::try_lock(&home.path().join("locks/worker-executor.lock"))
            .unwrap()
            .is_none(),
        "dedicated child should own its lease while executing"
    );
    let locks = home.path().join("locks");
    let group = super::group::Group::load(&locks)
        .unwrap()
        .expect("group must be journaled before compute");
    let boot_id = lillm_registry::WorkerIdentity::current(false, serde_json::Value::Null)
        .boot_id
        .unwrap();
    parent
        .kill()
        .await
        .expect("simulate unclean supervisor death");
    let old = db.jobs().get(job).await.unwrap().unwrap();
    let stop = CancellationToken::new();
    let observe = async {
        until_status(&db, job, JobStatus::Reconciling).await;
        stop.cancel();
    };
    let result = tokio::try_join!(
        supervise(&db, &ledger, config(home.path(), "two_steps"), stop.clone()),
        async {
            observe.await;
            Ok(())
        },
    );
    assert!(result.is_ok(), "restart supervise: {result:?}");
    let after = db.jobs().get(job).await.unwrap().unwrap();
    assert_eq!(
        after.fence, old.fence,
        "recovery must preserve the historic fence"
    );
    assert_eq!(after.attempt, 1, "recovery must not replay expensive work");
    assert!(
        super::process::try_lock(&home.path().join("locks/worker-executor.lock"))
            .unwrap()
            .is_some(),
        "orphaned compute must have exited before reconciliation"
    );
    assert!(
        !group.live(&boot_id).unwrap(),
        "the full process group must be gone before reconciliation"
    );
    assert!(
        !home.path().join("escaped").exists(),
        "watchdog must kill the helper, not wait for it to finish"
    );
    assert!(
        super::group::Group::load(&locks).unwrap().is_none(),
        "remove the group journal only once quiescent"
    );
    let state = ledger.status().await.unwrap();
    assert!(
        state.pending_unreconciled == 1 && state.held_micro_eur > 0,
        "unverified electricity remains reserved after restart: {state:?}"
    );
    assert!(
        !home.path().join("second").exists(),
        "there must be no second dispatch"
    );
}

#[tokio::test]
async fn direct_child_invocation_cannot_execute() {
    let result =
        run_child(|_| async { panic!("callback ran without an authenticated reservation") }).await;
    assert!(
        matches!(result, Err(WorkerError::Protocol(_))),
        "direct route should fail closed: {result:?}"
    );
}
