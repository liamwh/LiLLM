-- Run kind is immutable. Key by kind so a related job of a different kind
-- cannot prevent the matching training job from running.
CREATE UNIQUE INDEX jobs_single_live_training_kind ON jobs (run_id, kind)
WHERE run_id IS NOT NULL AND kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
    AND status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped');

-- An export ID names one immutable submission, even after its job finishes.
CREATE UNIQUE INDEX jobs_export_target ON jobs (lower(replace(json_extract(payload, '$.export_id'), '-', '')))
WHERE kind IN ('export_model', 'export_metrics', 'quantise') AND json_type(payload, '$.export_id') = 'text';

-- Backfill registries created before the queue owned run lifecycle. If both
-- exist, a live job supersedes historical terminal jobs for the same run.
WITH primary_jobs AS (
    SELECT j.run_id, j.status, j.started_at, j.finished_at, j.error_json,
        row_number() OVER (PARTITION BY j.run_id ORDER BY
            (j.status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped')) DESC,
            j.created_at DESC, j.id DESC) AS position,
        sum(j.attempt) OVER (PARTITION BY j.run_id) AS attempts,
        min(j.started_at) OVER (PARTITION BY j.run_id) AS first_start
    FROM jobs j JOIN runs r ON r.id = j.run_id AND r.kind = j.kind
    WHERE j.kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
)
UPDATE runs SET status = p.status,
    started_at = coalesce(runs.started_at, p.first_start), finished_at = p.finished_at,
    attempt_count = max(runs.attempt_count, p.attempts), failure_json = p.error_json
FROM primary_jobs p WHERE runs.id = p.run_id AND p.position = 1;

CREATE TRIGGER jobs_project_primary_insert AFTER INSERT ON jobs
WHEN NEW.kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
    AND NEW.run_id IS NOT NULL
    AND NEW.status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped')
BEGIN
    UPDATE runs SET status = NEW.status, finished_at = NEW.finished_at, failure_json = NEW.error_json
    WHERE id = NEW.run_id AND kind = NEW.kind;
END;

-- Only the live primary job can advance its run. A terminal job is historical
-- and a stale fence cannot cause a job status update in the first place.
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
