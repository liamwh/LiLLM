use std::fs;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn_pack::Reader;
use jiff::Timestamp;
use lillm_core::units::OptimizerStep;
use lillm_registry::{CancelOutcome, CheckpointRecord, Db, JobRecord, JobStatus, RunRecord};
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::events::{EventKind, GroupValue, ResumePayload, TrainStepPayload};
use lillm_telemetry::ledger::{EntryReason, Ledger, NewApproval, Owner, Page};
use lillm_train::checkpoint;
use lillm_train::config::TrainConfig;
use lillm_train::optim::MatrixOptimizer;
use lillm_train::scheduler::{Decay, Schedule};
use serde_json::json;
use uuid::Uuid;

use super::{Worker, attempt_events, cli, job, start_worker};

pub(super) fn configure(recipe: &mut TrainConfig) {
    recipe.accumulate_batches = NonZeroU64::new(2).unwrap();
    let MatrixOptimizer::Muon(matrix) = &mut recipe.optimizer.matrix else {
        panic!("resume fixture requires Muon for the recurring matrix group");
    };
    matrix.rate.peak_lr = 0.005;
    matrix.rate.peak_decay = 0.001;
    recipe.checkpoint_every = Some(NonZeroU64::MIN);
    recipe.limits.max_steps = OptimizerStep::new(5);
    recipe.schedule = Schedule::Wsd {
        warmup: OptimizerStep::new(2),
        stable: OptimizerStep::new(1),
        decay: OptimizerStep::new(2),
        start_fraction: 0.2,
        end_fraction: 0.1,
        curve: Decay::Linear,
    };
}

pub(super) async fn verify(
    home: &Path,
    db: &Db,
    ledger: &Ledger,
    worker: Worker,
    baseline: RunRecord,
    path: &str,
) {
    let uninterrupted = job(home, &pretrain_args(path, &baseline.id.to_string()));
    let original = head(db, baseline.id).await.unwrap();
    let interrupted: RunRecord = cli(
        home,
        &[
            "run",
            "create",
            "--config",
            path,
            "--dataset",
            &baseline.dataset_id.to_string(),
            "--tokenizer",
            &baseline.tokenizer_id.to_string(),
        ],
    );
    let (mut meter, approval) = Meter::activate(home, ledger).await;
    let queued: JobRecord = cli(home, &pretrain_args(path, &interrupted.id.to_string()));
    // The initial permit covers model construction. Five subsequent permits
    // cover the initial checkpoint, two microbatches, the update and the
    // first periodic checkpoint. A single immutable reading cannot settle
    // another work unit, even if the child has already requested one.
    for _ in 0..5 {
        meter.grant_next(ledger, queued.id).await;
    }
    let at_checkpoint = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            if let Some(record) = head(db, interrupted.id).await
                && record.optimizer_step > 0
            {
                break record;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("worker must publish a noninitial checkpoint while meter readings pause");
    assert_eq!(
        at_checkpoint.optimizer_step, 1,
        "meter stops forward progress after one update"
    );
    assert_eq!(
        at_checkpoint.kind, "periodic",
        "cancellation happens after nonterminal publication"
    );
    checkpoint::verify(&directory(home, &at_checkpoint)).unwrap();
    let cancellation: CancelOutcome = cli(home, &["job", "cancel", &queued.id.to_string()]);
    assert_eq!(
        cancellation,
        CancelOutcome::Requested,
        "real CLI cancellation is durable before readings resume"
    );
    let cancelled = meter.settle(db, queued.id).await;
    assert_eq!(
        cancelled.status,
        JobStatus::Cancelled,
        "supervisor reaps and settles the stopped child"
    );
    assert_eq!(
        head(db, interrupted.id).await.unwrap().id,
        at_checkpoint.id,
        "cancellation must not advance the verified head without another permit"
    );
    ledger
        .revoke_approval(approval, "fixture meter finished", fixture_owner())
        .await
        .unwrap();
    drop(worker);
    let _worker = start_worker(home, db).await;
    let resumed = job(home, &["run", "resume", &interrupted.id.to_string()]);
    let replayed = head(db, interrupted.id).await.unwrap();
    super::goodput::verify_resume(home, &at_checkpoint, &replayed).await;
    let run = db
        .registry()
        .get_run(interrupted.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (run.attempt_count, run.status),
        (2, JobStatus::Completed),
        "resume is a new complete attempt on the same run"
    );
    assert_eq!(
        replayed.optimizer_step, original.optimizer_step,
        "same final logical update"
    );
    let resumed_events = attempt_events(home, &resumed, "metrics");
    let lineage: ResumePayload = serde_json::from_value(
        resumed_events
            .iter()
            .find(|row| row.kind == EventKind::Resume)
            .unwrap()
            .payload
            .clone(),
    )
    .unwrap();
    assert_eq!(
        (lineage.from_checkpoint_id, lineage.optimizer_step),
        (at_checkpoint.id, 1),
        "attempt records the actual verified resume point"
    );
    let cancelled_events = attempt_events(home, &cancelled, "metrics");
    let joined = steps(cancelled_events.into_iter().chain(resumed_events));
    assert_eq!(
        joined.len(),
        5,
        "observe every committed update across two attempts"
    );
    for (row, multiplier) in joined.iter().zip([0.2, 1.0, 1.0, 0.55, 0.1]) {
        let matrix_rate = |rates: &[GroupValue]| {
            rates
                .iter()
                .find(|rate| rate.group == "matrix")
                .unwrap()
                .value
        };
        assert!(
            (matrix_rate(&row.lr) - 0.005 * multiplier).abs() < 1e-14,
            "actual WSD rate at update {}",
            row.index
        );
        assert!(
            (matrix_rate(&row.weight_decay) - 0.2).abs() < 1e-14,
            "decay coefficient stays fixed as actual LR changes"
        );
    }
    assert_eq!(
        joined,
        steps(attempt_events(home, &uninterrupted, "metrics")),
        "loss, data, depth and per-group schedule reproduce bit-for-bit across restart"
    );
    let baseline_dir = directory(home, &original);
    let replayed_dir = directory(home, &replayed);
    for file in ["model.bpk", "optimizer.bpk"] {
        assert_packs_match(&baseline_dir.join(file), &replayed_dir.join(file));
    }
    let state = |dir: &Path| {
        serde_json::from_slice::<serde_json::Value>(&fs::read(dir.join("state.json")).unwrap())
            .unwrap()
    };
    let (expected, actual) = (state(&baseline_dir), state(&replayed_dir));
    for key in ["cursor", "next_rate", "schedule_origin"] {
        assert_eq!(actual[key], expected[key], "same persisted {key}");
    }
    let status = ledger.status().await.unwrap();
    assert_eq!(
        (
            status.held_micro_eur,
            status.pending_unreconciled,
            status.locked_reserve_micro_eur
        ),
        (0, 0, 3_000_000),
        "both supervisors settled all attempts without unlocking reserve"
    );
}

fn pretrain_args<'a>(path: &'a str, run_id: &'a str) -> [&'a str; 6] {
    ["train", "pretrain", "--config", path, "--run", run_id]
}

#[derive(Debug, PartialEq)]
struct Step {
    index: u64,
    total_tokens: u64,
    loss_bits: u64,
    depth: Option<u32>,
    lr: Vec<GroupValue>,
    weight_decay: Vec<GroupValue>,
}

fn steps(events: impl IntoIterator<Item = lillm_telemetry::events::RawEvent>) -> Vec<Step> {
    events
        .into_iter()
        .filter(|row| row.kind == EventKind::TrainStep)
        .map(|row| {
            let step: TrainStepPayload = serde_json::from_value(row.payload).unwrap();
            Step {
                index: step.optimizer_step,
                total_tokens: step.total_tokens,
                loss_bits: step.train_ce_nats.to_bits(),
                depth: step.loop_count,
                lr: step.lr,
                weight_decay: step.weight_decay,
            }
        })
        .collect()
}

async fn head(db: &Db, run: Uuid) -> Option<CheckpointRecord> {
    let registry = db.registry();
    let id = registry
        .get_run(run)
        .await
        .unwrap()
        .unwrap()
        .last_checkpoint_id?;
    let record = registry.get_checkpoint(id).await.unwrap().unwrap();
    assert!(
        record.verified,
        "only verified checkpoint IDs can be run heads"
    );
    Some(record)
}

fn directory(home: &Path, cp: &CheckpointRecord) -> PathBuf {
    home.join("checkpoints").join(&cp.path_digest)
}

// Burn records bind optimiser tensors to parameter IDs, which legitimately
// differ between separately initialised runs. Compare all names, sizes,
// dtypes, counters and tensor bytes, not the unrelated per-run identities.
pub(super) fn assert_packs_match(expected: &Path, actual: &Path) {
    let expected = Reader::from_file_exact(expected).unwrap();
    let actual = Reader::from_file_exact(actual).unwrap();
    assert_eq!(
        expected.scalars(),
        actual.scalars(),
        "same counters by tensor name"
    );
    let mut a = expected.into_tensors().unwrap();
    let mut b = actual.into_tensors().unwrap();
    assert_eq!(
        a.len(),
        b.len(),
        "both records contain the same tensor inventory"
    );
    assert!(!a.is_empty(), "the test compared actual tensor values");
    a.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    b.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    for (a, b) in a.into_iter().zip(b) {
        let (name, dtype, shape, _, bytes) = a.into_parts().unwrap();
        let (name_b, dtype_b, shape_b, _, bytes_b) = b.into_parts().unwrap();
        assert_eq!(
            (&name, dtype, shape),
            (&name_b, dtype_b, shape_b),
            "same tensor identity and shape"
        );
        assert!(bytes[..] == bytes_b[..], "same values for {name}");
    }
}

fn fixture_owner() -> Owner {
    Owner::new("isolated CLI integration test").unwrap()
}

pub(super) struct Meter {
    path: PathBuf,
    staged: PathBuf,
    cumulative_joules: u64,
}

impl Meter {
    pub(super) async fn activate(home: &Path, ledger: &Ledger) -> (Self, Uuid) {
        let mut meter = Self {
            path: home.join("wall-feed.json"),
            staged: home.join("wall-feed.tmp"),
            cumulative_joules: 100,
        };
        meter.sample();
        let approval = ledger
            .record_approval(NewApproval {
                source_kind: EnergySourceKind::WallMeterFeed,
                tariff_micro_eur_per_kwh: 600_000,
                bound_watts_milli: None,
                approved_by: fixture_owner(),
                // Deliberately test-generated readings in the disposable home. The
                // production worker and accounting implementation are unchanged.
                provenance: json!({"purpose":"isolated cancellation fixture", "worker_wall_meter": {
                    "path": meter.path, "max_age_ms": 9_000, "bound_watts_milli": 1_000_000
                }}),
                valid_from: "2020-01-01T00:00:00Z".parse().unwrap(),
                valid_until: "2090-01-01T00:00:00Z".parse().unwrap(),
                allow_reserve: false,
                is_fixture: false,
            })
            .await
            .unwrap();
        (meter, approval)
    }

    fn sample(&mut self) -> Timestamp {
        self.cumulative_joules += 1;
        let time = Timestamp::now();
        let reading =
            json!({"timestamp":time,"unit":"J","cumulative_joules":self.cumulative_joules});
        fs::write(&self.staged, serde_json::to_vec(&reading).unwrap()).unwrap();
        fs::rename(&self.staged, &self.path).unwrap();
        time
    }

    pub(super) async fn grant_next(&mut self, ledger: &Ledger, job: Uuid) {
        let latest = |entries: Vec<lillm_telemetry::ledger::LedgerEntry>| {
            entries
                .into_iter()
                .rev()
                .find(|entry| entry.job_id == Some(job) && entry.reason == EntryReason::Charge)
                .map(|entry| entry.end_utc)
        };
        let from = self.sample();
        let mut sent = Instant::now();
        tokio::time::timeout(Duration::from_secs(8), async {
            loop {
                let feed = ledger
                    .history(Page {
                        after: 0,
                        limit: 1_000,
                    })
                    .await
                    .unwrap();
                if latest(feed).is_some_and(|end| end >= from) {
                    return;
                }
                // The worker requires a reading obtained after NEXT. Replace
                // a too-early sample only if no charge acknowledged it yet.
                if sent.elapsed() >= Duration::from_millis(1400) {
                    self.sample();
                    sent = Instant::now();
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("worker must account each permitted interval");
    }

    pub(super) async fn settle(&mut self, db: &Db, job: Uuid) -> JobRecord {
        tokio::time::timeout(Duration::from_secs(6), async {
            loop {
                let record = db.jobs().get(job).await.unwrap().unwrap();
                if record.status.is_finished() {
                    return record;
                }
                self.sample();
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .expect("cancellation must settle after a fresh shutdown reading")
    }
}
