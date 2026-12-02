use lillm_registry::JobKind;
use lillm_registry::specs::DeviceSelection;
use lillm_telemetry::events::{EventKind, LifecyclePayload};
use lillm_train::pretrain::Trainer;
use lillm_train::qualification::{self, Suite};
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use super::inputs::{self, Prepared, RegisteredCheckpoint};
use super::reporting::Attempt;
use super::{Result, invalid};

pub(super) fn run(
    attempt: &mut Attempt,
    run_id: Option<Uuid>,
    names: &[String],
    device: DeviceSelection,
) -> Result<()> {
    attempt.check_scope(run_id)?;
    if device != DeviceSelection::Cpu {
        return Err(invalid("The CUDA qualification worker is not available"));
    }
    for suite in qualification::parse_suites(names, run_id.is_some())? {
        attempt.permit()?;
        match suite {
            Suite::Environment => event(
                attempt,
                "environment",
                &json!({"backend": "burn-flex", "device": "cpu", "dtype": "f32", "lillm_version": env!("CARGO_PKG_VERSION"), "cuda_compiled": cfg!(feature = "cuda")}),
            )?,
            Suite::Forward => event(attempt, "forward", &qualification::forward(false)?)?,
            Suite::Backward => event(attempt, "backward", &qualification::backward()?)?,
            Suite::Stability => event(attempt, "stability", &qualification::forward(true)?)?,
            Suite::Checkpoint => verify_checkpoint(
                attempt,
                run_id.ok_or_else(|| invalid("Checkpoint suite requires a registered run"))?,
            )?,
        }
    }
    Ok(())
}

fn verify_checkpoint(attempt: &mut Attempt, run_id: Uuid) -> Result<()> {
    let (source, recipe, prepared) = attempt.reactor.block_on(async {
        let registry = attempt.registry();
        let home = attempt.ctx.home();
        let run = inputs::get_run(&registry, run_id).await?;
        let id = run
            .last_checkpoint_id
            .ok_or_else(|| invalid("No verified pretraining checkpoint"))?;
        if run.kind != JobKind::Pretrain {
            return Err(invalid(
                "Checkpoint qualification requires a pretraining run",
            ));
        }
        let source = RegisteredCheckpoint::lookup(home, &registry, id).await?;
        let recipe = inputs::training_recipe(&run.config_toml, DeviceSelection::Cpu)?;
        let prepared = Prepared::open(home, &registry, run.dataset_id, run.tokenizer_id).await?;
        Ok::<_, super::Error>((source, recipe, prepared))
    })?;
    let manifest = lillm_train::checkpoint::verify(&source.path)?;
    source.check(&manifest)?;
    if manifest.metadata.lineage.run_id != run_id {
        return Err(invalid(
            "Qualification checkpoint belongs to a different run",
        ));
    }
    let data = prepared.training_source(&recipe, super::runtime::training_epochs(&recipe)?)?;
    let trainer = Trainer::resume(&source.path, &recipe, &data, attempt)?;
    event(
        attempt,
        "checkpoint",
        &json!({"checkpoint_id": manifest.checkpoint_id,
        "scope": "native_fingerprints_and_exact_recipe_restore", "run_id": run_id,
        "recipe_digest": manifest.metadata.recipe_digest, "burn_version": manifest.burn_version,
        "optimizer_step": trainer.progress().step, "valid_tokens": trainer.progress().valid_tokens}),
    )
}

fn event(attempt: &mut Attempt, suite: &'static str, result: &impl Serialize) -> Result<()> {
    let mut payload = LifecyclePayload::new("qualification_passed");
    payload.provenance = Some(json!({"suite": suite, "result": result}));
    attempt.event(EventKind::Lifecycle, &payload)
}
