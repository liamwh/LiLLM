//! Explicit, one-way activation of the project's SQLite electricity ledger.

use std::{
    io::{self, Write},
    process::ExitCode,
};

use lillm_telemetry::ledger::Ledger;
use serde_json::json;

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    match activate().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // Return failure even when stderr itself is unavailable.
            drop(writeln!(
                io::stderr().lock(),
                "lillm-activate-energy-ledger: {error}"
            ));
            ExitCode::FAILURE
        }
    }
}

async fn activate() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args_os().len() != 1 {
        return Err("usage: LILLM_HOME=/absolute/path lillm-activate-energy-ledger".into());
    }
    let home = std::env::var_os("LILLM_HOME").ok_or("LILLM_HOME must be set")?;
    let ledger = Ledger::activate_project(std::path::Path::new(&home)).await?;
    let status = ledger.status().await?;
    let autonomy = ledger.bootstrap_autonomy_status().await?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(
        &mut stdout,
        &json!({
            "project": status,
            "bootstrap_autonomy": autonomy,
        }),
    )?;
    writeln!(stdout)?;
    Ok(())
}
