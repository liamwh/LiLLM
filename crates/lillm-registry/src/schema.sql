CREATE TABLE datasets (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'ready', 'failed')),
    manifest_json TEXT NOT NULL CHECK (json_valid(manifest_json)),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE tokenizers (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    dataset_id TEXT REFERENCES datasets(id),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'ready', 'failed')),
    manifest_json TEXT NOT NULL CHECK (json_valid(manifest_json)),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE model_configs (
    digest TEXT PRIMARY KEY NOT NULL CHECK (length(digest) = 64 AND digest NOT GLOB '*[^0-9a-f]*'),
    toml TEXT NOT NULL,
    config_json TEXT NOT NULL CHECK (json_valid(config_json)),
    parameter_count INTEGER NOT NULL CHECK (parameter_count >= 0),
    family TEXT NOT NULL,
    profile TEXT NOT NULL
) STRICT;

CREATE TABLE experiments (
    id TEXT PRIMARY KEY NOT NULL,
    config_json TEXT NOT NULL CHECK (json_valid(config_json)),
    version INTEGER NOT NULL CHECK (version >= 0),
    parent_id TEXT REFERENCES experiments(id),
    status TEXT NOT NULL CHECK (status IN ('draft', 'queued', 'running', 'completed', 'failed', 'cancelled', 'budget_stopped')),
    allocated_cost_micro_eur INTEGER NOT NULL CHECK (allocated_cost_micro_eur >= 0),
    selection_rule TEXT NOT NULL CHECK (json_valid(selection_rule)),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE runs (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    stage TEXT NOT NULL,
    experiment_id TEXT REFERENCES experiments(id),
    parent_run_id TEXT REFERENCES runs(id),
    config_digest TEXT NOT NULL REFERENCES model_configs(digest),
    config_toml TEXT NOT NULL,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    tokenizer_id TEXT NOT NULL REFERENCES tokenizers(id),
    base_checkpoint_id TEXT REFERENCES checkpoints(id),
    seed TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'validating', 'reserved', 'running', 'cancel_requested', 'stopping', 'completed', 'failed', 'cancelled', 'budget_stopped', 'interrupted', 'reconciling')),
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    attempt_count INTEGER NOT NULL CHECK (attempt_count BETWEEN 0 AND 4294967295),
    last_checkpoint_id TEXT REFERENCES checkpoints(id),
    summary_json TEXT CHECK (json_valid(summary_json)),
    failure_json TEXT CHECK (json_valid(failure_json)),
    lineage_json TEXT NOT NULL CHECK (json_valid(lineage_json))
) STRICT;

CREATE TABLE workers (
    worker_id TEXT PRIMARY KEY NOT NULL,
    hostname TEXT NOT NULL,
    pid INTEGER NOT NULL CHECK (pid BETWEEN 1 AND 4294967295),
    process_start_time_ticks INTEGER CHECK (process_start_time_ticks >= 0),
    boot_id TEXT,
    cuda INTEGER NOT NULL CHECK (cuda IN (0, 1)),
    versions_json TEXT NOT NULL CHECK (json_valid(versions_json)),
    last_heartbeat_at TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('online', 'offline'))
) STRICT;

CREATE TABLE jobs (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('download_dataset', 'prepare_dataset', 'train_tokenizer', 'pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill', 'evaluate', 'benchmark', 'qualify', 'generate', 'export_model', 'export_metrics', 'quantise', 'inspect')),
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

CREATE INDEX jobs_claim_order ON jobs (priority DESC, created_at, id) WHERE status IN ('queued', 'reserved');
CREATE INDEX jobs_active_owner ON jobs (claimed_by, heartbeat_at) WHERE status IN ('running', 'cancel_requested', 'stopping');
CREATE INDEX jobs_by_creation ON jobs (created_at, id);
CREATE INDEX jobs_by_status ON jobs (status, created_at, id);
CREATE INDEX jobs_by_run ON jobs (run_id, created_at, id);

CREATE TABLE idempotency_keys (
    key TEXT PRIMARY KEY NOT NULL,
    job_id TEXT NOT NULL UNIQUE REFERENCES jobs(id),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE checkpoints (
    id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id),
    attempt_id TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    optimizer_step INTEGER NOT NULL CHECK (optimizer_step >= 0),
    kind TEXT NOT NULL,
    path_digest TEXT NOT NULL CHECK (length(path_digest) = 64 AND path_digest NOT GLOB '*[^0-9a-f]*'),
    bytes INTEGER NOT NULL CHECK (bytes >= 0),
    metrics_json TEXT NOT NULL CHECK (json_valid(metrics_json)),
    parent_checkpoint_id TEXT REFERENCES checkpoints(id),
    created_at TEXT NOT NULL,
    verified INTEGER NOT NULL CHECK (verified IN (0, 1))
) STRICT;

CREATE TABLE exports (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('model', 'metrics')),
    format TEXT NOT NULL,
    source_checkpoint_id TEXT REFERENCES checkpoints(id),
    source_run_ids TEXT NOT NULL CHECK (json_type(source_run_ids) = 'array'),
    request_json TEXT NOT NULL CHECK (json_valid(request_json)),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'validated', 'failed', 'unsupported')),
    validation_json TEXT CHECK (json_valid(validation_json)),
    file_path_digest TEXT CHECK (length(file_path_digest) = 64 AND file_path_digest NOT GLOB '*[^0-9a-f]*'),
    file_bytes INTEGER CHECK (file_bytes >= 0),
    runtime_versions_json TEXT NOT NULL CHECK (json_valid(runtime_versions_json)),
    created_at TEXT NOT NULL,
    finished_at TEXT,
    reason TEXT,
    CHECK ((kind = 'model' AND source_checkpoint_id IS NOT NULL AND json_array_length(source_run_ids) = 0)
        OR (kind = 'metrics' AND source_checkpoint_id IS NULL))
) STRICT;

CREATE TRIGGER exports_check_source_runs BEFORE INSERT ON exports
WHEN EXISTS (
    SELECT 1 FROM json_each(NEW.source_run_ids) AS source
    WHERE source.type <> 'text' OR NOT EXISTS (SELECT 1 FROM runs WHERE id = source.value)
)
BEGIN
    SELECT RAISE(ABORT, 'export references an unknown source run');
END;
