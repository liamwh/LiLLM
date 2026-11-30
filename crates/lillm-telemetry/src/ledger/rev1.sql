CREATE TABLE energy_config (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    cap_micro_eur INTEGER NOT NULL CHECK (cap_micro_eur > 0),
    planned_micro_eur INTEGER NOT NULL CHECK (planned_micro_eur >= 0),
    locked_reserve_micro_eur INTEGER NOT NULL CHECK (locked_reserve_micro_eur >= 0),
    revision INTEGER NOT NULL CHECK (revision > 0),
    migration_blocked INTEGER NOT NULL DEFAULT 0 CHECK (migration_blocked IN (0, 1)),
    fixture INTEGER NOT NULL DEFAULT 0 CHECK (fixture IN (0, 1))
) STRICT;
INSERT INTO energy_config (id, cap_micro_eur, planned_micro_eur, locked_reserve_micro_eur, revision)
VALUES (1, 10000000, 8000000, 2000000, 1);

CREATE TABLE energy_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    charged_micro_eur INTEGER NOT NULL DEFAULT 0 CHECK (charged_micro_eur >= 0),
    held_micro_eur INTEGER NOT NULL DEFAULT 0 CHECK (held_micro_eur >= 0),
    locked_micro_eur INTEGER NOT NULL CHECK (locked_micro_eur >= 0),
    pending_unreconciled INTEGER NOT NULL DEFAULT 0 CHECK (pending_unreconciled >= 0)
) STRICT;
INSERT INTO energy_state (id, locked_micro_eur) VALUES (1, 2000000);

CREATE TABLE energy_approvals (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('wall_meter_feed', 'conservative_bound', 'fixture_fake')),
    tariff_micro_eur_per_kwh INTEGER NOT NULL CHECK (tariff_micro_eur_per_kwh > 0),
    bound_watts_milli INTEGER CHECK (bound_watts_milli > 0),
    approved_by TEXT NOT NULL,
    provenance TEXT NOT NULL CHECK (json_valid(provenance)),
    valid_from TEXT NOT NULL,
    valid_until TEXT NOT NULL,
    allow_reserve INTEGER NOT NULL CHECK (allow_reserve IN (0, 1)),
    fixture INTEGER NOT NULL CHECK (fixture IN (0, 1)),
    revoked_at TEXT,
    revoked_by TEXT,
    revocation_reason TEXT,
    CHECK ( (source_kind = 'conservative_bound') = (bound_watts_milli IS NOT NULL) ),
    CHECK (source_kind != 'fixture_fake' OR fixture = 1)
) STRICT;

CREATE TABLE energy_reservations (
    id TEXT PRIMARY KEY NOT NULL,
    job_id TEXT NOT NULL UNIQUE,
    run_id TEXT,
    approval_id TEXT NOT NULL REFERENCES energy_approvals(id),
    reserved_at TEXT NOT NULL,
    max_micro_eur INTEGER NOT NULL CHECK (max_micro_eur > 0),
    remaining_micro_eur INTEGER NOT NULL CHECK (remaining_micro_eur BETWEEN 0 AND max_micro_eur),
    shutdown_margin_micro_eur INTEGER NOT NULL CHECK (shutdown_margin_micro_eur BETWEEN 0 AND max_micro_eur),
    status TEXT NOT NULL CHECK (status IN ('held', 'reconciling', 'released')),
    last_end_utc TEXT,
    baseline_joules INTEGER CHECK (baseline_joules >= 0),
    finalized INTEGER NOT NULL DEFAULT 0 CHECK (finalized IN (0, 1)),
    unbooked_micro_eur INTEGER NOT NULL DEFAULT 0 CHECK (unbooked_micro_eur >= 0),
    release_reason TEXT CHECK (release_reason IN ('job_completed', 'job_failed', 'cancelled', 'budget_stopped', 'owner_forced', 'reconciled')),
    released_micro_eur INTEGER NOT NULL DEFAULT 0 CHECK (released_micro_eur >= 0),
    fixture INTEGER NOT NULL CHECK (fixture IN (0, 1)),
    CHECK (status != 'released' OR (remaining_micro_eur = 0 AND unbooked_micro_eur = 0 AND release_reason IS NOT NULL)),
    CHECK (unbooked_micro_eur = 0 OR status = 'reconciling')
) STRICT;

CREATE TABLE energy_entries (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    job_id TEXT,
    run_id TEXT,
    reservation_id TEXT REFERENCES energy_reservations(id),
    source_kind TEXT CHECK (source_kind IN ('wall_meter_feed', 'conservative_bound', 'fixture_fake', 'unavailable', 'owner_external')),
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL DEFAULT 0 CHECK (elapsed_ms >= 0),
    energy_joules INTEGER CHECK (energy_joules >= 0),
    cost_micro_eur INTEGER NOT NULL DEFAULT 0 CHECK (cost_micro_eur >= 0),
    tariff_micro_eur_per_kwh INTEGER CHECK (tariff_micro_eur_per_kwh > 0),
    is_estimate INTEGER NOT NULL DEFAULT 0 CHECK (is_estimate IN (0, 1)),
    is_bound INTEGER NOT NULL DEFAULT 0 CHECK (is_bound IN (0, 1)),
    reason TEXT NOT NULL CHECK (reason IN ('reservation', 'charge', 'release', 'correction', 'owner_external', 'reconcile', 'reserve_release', 'migration')),
    provenance TEXT NOT NULL CHECK (json_valid(provenance)),
    reconciliation_status TEXT NOT NULL DEFAULT 'ok' CHECK (reconciliation_status IN ('ok', 'pending', 'reconciled')),
    fixture INTEGER NOT NULL CHECK (fixture IN (0, 1))
) STRICT;
CREATE INDEX energy_entry_reservation_idx ON energy_entries (reservation_id, reason, end_utc);
CREATE TRIGGER energy_entries_no_update BEFORE UPDATE ON energy_entries BEGIN
    SELECT RAISE(ABORT, 'energy_entries is append-only');
END;
CREATE TRIGGER energy_entries_no_delete BEFORE DELETE ON energy_entries BEGIN
    SELECT RAISE(ABORT, 'energy_entries is append-only');
END;

CREATE TABLE energy_reserve_releases (
    id TEXT PRIMARY KEY NOT NULL,
    entry_id TEXT NOT NULL UNIQUE REFERENCES energy_entries(id),
    reservation_id TEXT REFERENCES energy_reservations(id),
    amount_micro_eur INTEGER NOT NULL CHECK (amount_micro_eur >= 0),
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    actor TEXT NOT NULL CHECK (length(trim(actor)) > 0),
    released_at TEXT NOT NULL
) STRICT;
