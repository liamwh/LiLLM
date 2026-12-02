CREATE INDEX energy_reservation_run_idx ON energy_reservations (run_id);
CREATE INDEX energy_entry_receipt_idx ON energy_entries (reservation_id, reason, seq);

-- A missing stop record leaves prior active time unknown, even if an owner
-- later reconciles the reservation's electricity.
CREATE TABLE energy_attempt_times (
    reservation_id TEXT PRIMARY KEY NOT NULL REFERENCES energy_reservations(id),
    attempt_id TEXT NOT NULL UNIQUE,
    active_ns INTEGER NOT NULL CHECK (active_ns >= 0)
) STRICT;

CREATE TABLE energy_validation_receipts (
    run_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence > 0),
    optimizer_step INTEGER NOT NULL CHECK (optimizer_step >= 0),
    event_sha256 BLOB NOT NULL CHECK (length(event_sha256) = 32),
    reservation_id TEXT NOT NULL REFERENCES energy_reservations(id),
    elapsed_ms INTEGER CHECK (elapsed_ms >= 0),
    charge_entry_id TEXT REFERENCES energy_entries(id),
    bound_watts_milli INTEGER CHECK (bound_watts_milli > 0),
    tariff_micro_eur_per_kwh INTEGER CHECK (tariff_micro_eur_per_kwh > 0),
    wall_joules INTEGER CHECK (wall_joules > 0),
    cost_micro_eur INTEGER CHECK (cost_micro_eur > 0),
    PRIMARY KEY (run_id, attempt_id, sequence),
    CHECK ((charge_entry_id IS NULL) = (bound_watts_milli IS NULL)
        AND (charge_entry_id IS NULL) = (tariff_micro_eur_per_kwh IS NULL)
        AND (charge_entry_id IS NULL) = (wall_joules IS NULL)
        AND (charge_entry_id IS NULL) = (cost_micro_eur IS NULL))
) STRICT, WITHOUT ROWID;

CREATE TRIGGER energy_attempt_times_no_update BEFORE UPDATE ON energy_attempt_times BEGIN
    SELECT RAISE(ABORT, 'attempt times are immutable');
END;
CREATE TRIGGER energy_attempt_times_no_delete BEFORE DELETE ON energy_attempt_times BEGIN
    SELECT RAISE(ABORT, 'attempt times are immutable');
END;
CREATE TRIGGER energy_attempt_times_no_replace BEFORE INSERT ON energy_attempt_times
WHEN EXISTS (SELECT 1 FROM energy_attempt_times
    WHERE reservation_id = NEW.reservation_id OR attempt_id = NEW.attempt_id) BEGIN
    SELECT RAISE(ABORT, 'attempt times are immutable');
END;

CREATE TRIGGER energy_validation_receipts_no_update BEFORE UPDATE ON energy_validation_receipts BEGIN
    SELECT RAISE(ABORT, 'validation receipts are immutable');
END;
CREATE TRIGGER energy_validation_receipts_no_delete BEFORE DELETE ON energy_validation_receipts BEGIN
    SELECT RAISE(ABORT, 'validation receipts are immutable');
END;
CREATE TRIGGER energy_validation_receipts_no_replace BEFORE INSERT ON energy_validation_receipts
WHEN EXISTS (SELECT 1 FROM energy_validation_receipts
    WHERE run_id = NEW.run_id AND attempt_id = NEW.attempt_id AND sequence = NEW.sequence) BEGIN
    SELECT RAISE(ABORT, 'validation receipts are immutable');
END;
