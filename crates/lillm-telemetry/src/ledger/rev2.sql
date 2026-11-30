CREATE TEMP TABLE energy_rev2_decision (released INTEGER, blocked INTEGER, at TEXT);
INSERT INTO energy_rev2_decision
WITH history AS (
    SELECT total(amount_micro_eur) AS released FROM energy_reserve_releases
    WHERE reservation_id IS NULL
), totals AS (
    SELECT
        (SELECT total(cost_micro_eur) FROM energy_entries
            WHERE reason IN ('charge', 'correction', 'reconcile', 'owner_external')) AS charged,
        (SELECT total(remaining_micro_eur) FROM energy_reservations
            WHERE status != 'released') AS held,
        (SELECT count(*) FROM energy_reservations WHERE status = 'reconciling') AS pending
)
SELECT CAST(released AS INTEGER),
    migration_blocked OR revision != 1 OR cap_micro_eur != 10000000
    OR locked_reserve_micro_eur != 2000000 OR released NOT BETWEEN 0 AND 2000000
    OR planned_micro_eur != 8000000 + released OR locked_micro_eur != 2000000 - released
    OR charged != charged_micro_eur OR held != held_micro_eur OR pending != pending_unreconciled
    OR charged + held + locked_micro_eur > 10000000
    OR charged + held + (3000000 - released) > 15000000,
    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
FROM energy_config JOIN energy_state USING (id) CROSS JOIN history CROSS JOIN totals;

UPDATE energy_config SET cap_micro_eur = 15000000, locked_reserve_micro_eur = 3000000, revision = 2,
    planned_micro_eur = 12000000 + CASE WHEN blocked THEN 0 ELSE released END,
    migration_blocked = blocked
FROM energy_rev2_decision WHERE id = 1;
UPDATE energy_state SET locked_micro_eur = 3000000 - released
FROM energy_rev2_decision WHERE id = 1 AND NOT blocked;

INSERT INTO energy_entries (id, start_utc, end_utc, reason, provenance, reconciliation_status, fixture)
WITH token AS (
    SELECT printf('%012x', CAST(strftime('%s', 'now') AS INTEGER) * 1000
        + CAST(substr(strftime('%f', 'now'), 4, 3) AS INTEGER)) AS millis,
        lower(hex(randomblob(10))) AS randomness
)
SELECT substr(millis, 1, 8) || '-' || substr(millis, 9, 4) || '-7'
    || substr(randomness, 1, 3) || '-a' || substr(randomness, 4, 3) || '-'
    || substr(randomness, 7, 12), at, at, 'migration',
    json_object('from_revision', 1, 'to_revision', 2, 'historical_release_micro_eur', released,
        'decision', CASE WHEN blocked THEN 'inconsistent_rev1_budget' ELSE 'preserved_history' END),
    CASE WHEN blocked THEN 'pending' ELSE 'ok' END, fixture
FROM energy_config CROSS JOIN energy_rev2_decision CROSS JOIN token;
DROP TABLE energy_rev2_decision;

CREATE TRIGGER energy_approval_fixture_insert BEFORE INSERT ON energy_approvals
WHEN NEW.fixture != (SELECT fixture FROM energy_config WHERE id = 1) BEGIN
    SELECT RAISE(ABORT, 'approval fixture mode mismatch');
END;
CREATE TRIGGER energy_reservation_fixture_insert BEFORE INSERT ON energy_reservations
WHEN NEW.fixture != (SELECT fixture FROM energy_config WHERE id = 1)
    OR NEW.fixture != (SELECT fixture FROM energy_approvals WHERE id = NEW.approval_id) BEGIN
    SELECT RAISE(ABORT, 'reservation fixture mode mismatch');
END;
CREATE TRIGGER energy_entry_fixture_insert BEFORE INSERT ON energy_entries
WHEN NEW.fixture != (SELECT fixture FROM energy_config WHERE id = 1) BEGIN
    SELECT RAISE(ABORT, 'entry fixture mode mismatch');
END;
CREATE TRIGGER energy_config_fixture_immutable BEFORE UPDATE OF fixture ON energy_config
WHEN OLD.fixture != NEW.fixture BEGIN
    SELECT RAISE(ABORT, 'database fixture mode is immutable');
END;
