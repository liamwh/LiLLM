CREATE TABLE manual_selections (
    id TEXT PRIMARY KEY NOT NULL,
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    owner TEXT NOT NULL CHECK (length(owner) BETWEEN 1 AND 120),
    input_json TEXT NOT NULL CHECK (json_valid(input_json) AND json_type(input_json) = 'object'),
    evidence_json TEXT NOT NULL CHECK (json_valid(evidence_json) AND json_type(evidence_json) = 'object'),
    created_at TEXT NOT NULL
) STRICT;

CREATE INDEX manual_selections_experiment ON manual_selections(experiment_id, created_at, id);

CREATE TRIGGER manual_selections_no_update BEFORE UPDATE ON manual_selections
BEGIN SELECT RAISE(ABORT, 'manual selections are immutable'); END;

CREATE TRIGGER manual_selections_no_delete BEFORE DELETE ON manual_selections
BEGIN SELECT RAISE(ABORT, 'manual selections are immutable'); END;
