-- Keep foreign_keys enabled. Temporarily defer the inbound references while
-- replacing jobs, then reinsert the parent rows under their original name.
-- Copying into a differently named table before the drop would not clear
-- SQLite's deferred violation counters for the existing child rows.
PRAGMA defer_foreign_keys = ON;
CREATE TEMP TABLE registry_1003_jobs AS SELECT * FROM jobs;
DROP TABLE jobs;

CREATE TABLE jobs (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('download_dataset', 'prepare_dataset', 'train_tokenizer', 'pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill', 'evaluate', 'benchmark', 'qualify', 'generate', 'export_model', 'export_metrics', 'quantise', 'inspect', 'statistical_fit', 'statistical_evaluate', 'statistical_generate')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'validating', 'reserved', 'running', 'cancel_requested', 'stopping', 'completed', 'failed', 'cancelled', 'budget_stopped', 'interrupted', 'reconciling')),
    run_id TEXT REFERENCES runs(id),
    payload TEXT NOT NULL CHECK (json_valid(payload)),
    priority INTEGER NOT NULL CHECK (priority BETWEEN -2147483648 AND 2147483647),
    idempotency_key TEXT,
    max_cost_micro_eur INTEGER CHECK (max_cost_micro_eur >= 0),
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
    cancel_reason TEXT,
    claimed_by TEXT REFERENCES workers(worker_id),
    fence INTEGER UNIQUE CHECK (fence > 0),
    heartbeat_at TEXT,
    progress_json TEXT NOT NULL DEFAULT 'null' CHECK (json_valid(progress_json)),
    result_json TEXT CHECK (json_valid(result_json)),
    error_json TEXT CHECK (json_valid(error_json)),
    attempt INTEGER NOT NULL DEFAULT 0 CHECK (attempt BETWEEN 0 AND 4294967295),
    CHECK ((claimed_by IS NULL) = (fence IS NULL))
) STRICT;

INSERT INTO jobs SELECT * FROM temp.registry_1003_jobs;
DROP TABLE temp.registry_1003_jobs;

CREATE INDEX jobs_claim_order ON jobs (priority DESC, created_at, id) WHERE status IN ('queued', 'reserved');
CREATE INDEX jobs_active_owner ON jobs (claimed_by, heartbeat_at) WHERE status IN ('running', 'cancel_requested', 'stopping');
CREATE INDEX jobs_by_creation ON jobs (created_at, id);
CREATE INDEX jobs_by_status ON jobs (status, created_at, id);
CREATE INDEX jobs_by_run ON jobs (run_id, created_at, id);

CREATE UNIQUE INDEX jobs_single_live_training_kind ON jobs (run_id, kind)
WHERE run_id IS NOT NULL AND kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
    AND status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped');

CREATE UNIQUE INDEX jobs_export_target ON jobs (lower(replace(json_extract(payload, '$.export_id'), '-', '')))
WHERE kind IN ('export_model', 'export_metrics', 'quantise') AND json_type(payload, '$.export_id') = 'text';

-- Reinstall the projections only after copying so historical rows cannot
-- overwrite a run's status, timestamps, attempt count or failure evidence.
CREATE TRIGGER jobs_project_primary_insert AFTER INSERT ON jobs
WHEN NEW.kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
    AND NEW.run_id IS NOT NULL
    AND NEW.status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped')
BEGIN
    UPDATE runs SET status = NEW.status, finished_at = NEW.finished_at, failure_json = NEW.error_json
    WHERE id = NEW.run_id AND kind = NEW.kind;
END;

CREATE TRIGGER jobs_project_primary_transition AFTER UPDATE OF status ON jobs
WHEN NEW.kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
    AND NEW.run_id IS NOT NULL AND NEW.status <> OLD.status
    AND OLD.status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped')
BEGIN
    UPDATE runs SET status = NEW.status,
        started_at = coalesce(runs.started_at, NEW.started_at), finished_at = NEW.finished_at,
        attempt_count = runs.attempt_count + NEW.attempt - OLD.attempt, failure_json = NEW.error_json
    WHERE id = NEW.run_id AND kind = NEW.kind;
END;

CREATE UNIQUE INDEX jobs_statistical_fit_target ON jobs (lower(replace(json_extract(payload, '$.model_id'), '-', '')))
WHERE kind = 'statistical_fit' AND json_type(payload, '$.model_id') = 'text'
    AND status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped');

CREATE TABLE statistical_models (
    id TEXT PRIMARY KEY NOT NULL,
    format_version INTEGER NOT NULL CHECK (format_version = 1),
    artifact_digest TEXT NOT NULL UNIQUE CHECK (length(artifact_digest) = 64 AND artifact_digest NOT GLOB '*[^0-9a-f]*'),
    bytes INTEGER NOT NULL CHECK (bytes > 0),
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    tokenizer_id TEXT NOT NULL REFERENCES tokenizers(id),
    comparator_run_id TEXT GENERATED ALWAYS AS (json_extract(source, '$.comparator_run_id')) VIRTUAL REFERENCES runs(id),
    source TEXT NOT NULL CHECK (json_type(source) = 'object'),
    fit_job_id TEXT NOT NULL UNIQUE REFERENCES jobs(id),
    facts TEXT NOT NULL CHECK (json_type(facts) = 'object'),
    created_at TEXT NOT NULL
) STRICT;

CREATE INDEX statistical_models_by_creation ON statistical_models (created_at, id);

-- Check the complete schema while failures can still abort the migration.
CREATE TEMP TABLE registry_1003_fk_check (violations INTEGER CHECK (violations = 0));
INSERT INTO temp.registry_1003_fk_check SELECT count(*) FROM pragma_foreign_key_check;
DROP TABLE temp.registry_1003_fk_check;
PRAGMA defer_foreign_keys = OFF;
