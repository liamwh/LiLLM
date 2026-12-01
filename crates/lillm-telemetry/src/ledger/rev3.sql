CREATE TABLE energy_bootstrap_registry (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    identity TEXT NOT NULL CHECK (length(identity) = 32)
) STRICT;
INSERT INTO energy_bootstrap_registry VALUES (1, lower(hex(randomblob(16))));

CREATE TRIGGER energy_bootstrap_registry_no_update BEFORE UPDATE ON energy_bootstrap_registry BEGIN
    SELECT RAISE(ABORT, 'bootstrap registry identity is immutable');
END;
CREATE TRIGGER energy_bootstrap_registry_no_delete BEFORE DELETE ON energy_bootstrap_registry BEGIN
    SELECT RAISE(ABORT, 'bootstrap registry identity is immutable');
END;

CREATE TABLE energy_bootstrap_import (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    had_ledger INTEGER NOT NULL CHECK (had_ledger IN (0, 1)),
    entry_id TEXT NOT NULL UNIQUE REFERENCES energy_entries(id),
    settled_micro_eur INTEGER NOT NULL CHECK (settled_micro_eur BETWEEN 0 AND 1500000),
    held_micro_eur INTEGER NOT NULL CHECK (held_micro_eur BETWEEN 0 AND 1500000),
    pending INTEGER NOT NULL CHECK (pending BETWEEN 0 AND held_micro_eur),
    CHECK (settled_micro_eur + held_micro_eur <= 1500000),
    CHECK ((held_micro_eur = 0) = (pending = 0))
) STRICT;

CREATE TRIGGER energy_bootstrap_import_no_update BEFORE UPDATE ON energy_bootstrap_import BEGIN
    SELECT RAISE(ABORT, 'bootstrap import is immutable');
END;
CREATE TRIGGER energy_bootstrap_import_no_delete BEFORE DELETE ON energy_bootstrap_import BEGIN
    SELECT RAISE(ABORT, 'bootstrap import is immutable');
END;
