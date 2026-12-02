use std::io;
use std::path::{Path, PathBuf};

use burn::prelude::Device;
use lillm_registry::specs::WeightSelection;
use lillm_registry::{CheckpointRecord, Registry};
use lillm_train::averaging::{self, DerivedWeights};
use lillm_train::config::Sha256Digest;
use lillm_train::pretrain::CallbackError;
use uuid::Uuid;

pub(crate) enum Sources<'a> {
    Ema {
        path: PathBuf,
        checkpoint: Uuid,
    },
    Tail {
        paths: Vec<PathBuf>,
        weights: Option<&'a [f64]>,
        earlier: &'a [Uuid],
        checkpoint: Uuid,
    },
}

impl<'a> Sources<'a> {
    /// Resolve only verified ancestors on the selected checkpoint's chain.
    /// Hash and tensor validation happen under separate worker permits in `load`.
    pub(crate) async fn resolve(
        home: &Path,
        registry: &Registry<'_>,
        selected: &CheckpointRecord,
        selection: &'a WeightSelection,
    ) -> Result<Self, CallbackError> {
        selection.validate_for(selected.id)?;
        let root = home.join("checkpoints");
        require_directory(&root)?;
        let last = checkpoint_path(&root, selected)?;
        let WeightSelection::Tail {
            earlier_checkpoints,
            weights,
        } = selection
        else {
            return Ok(Self::Ema {
                path: last,
                checkpoint: selected.id,
            });
        };
        let mut paths = Vec::with_capacity(earlier_checkpoints.len() + 1);
        paths.push(last);
        let mut next = selected.parent_checkpoint_id;
        let mut before_step = selected.optimizer_step;
        let mut remaining = earlier_checkpoints.iter().rev();
        let mut wanted = remaining.next();
        for _ in 0..4096 {
            let Some(target) = wanted else {
                paths.reverse();
                return Ok(Self::Tail {
                    paths,
                    weights: weights.as_deref(),
                    earlier: earlier_checkpoints,
                    checkpoint: selected.id,
                });
            };
            let id = next.ok_or_else(|| {
                invalid("tail source is not an ancestor of the selected checkpoint")
            })?;
            let record = registry
                .get_checkpoint(id)
                .await?
                .filter(|record| {
                    record.verified
                        && record.run_id == selected.run_id
                        && record.optimizer_step <= before_step
                })
                .ok_or_else(|| invalid("broken or incompatible tail checkpoint lineage"))?;
            if record.id == *target {
                paths.push(checkpoint_path(&root, &record)?);
                wanted = remaining.next();
            }
            next = record.parent_checkpoint_id;
            before_step = record.optimizer_step;
        }
        Err(invalid("tail average checkpoint ancestry exceeds the inspection bound").into())
    }

    pub(crate) fn load(
        self,
        device: &Device,
        mut permit: impl FnMut(&Path) -> Result<(), CallbackError>,
    ) -> Result<DerivedWeights, CallbackError> {
        let averaged = match self {
            Self::Ema { path, checkpoint } => {
                permit(&path)?;
                let result = averaging::ema_checkpoint(&path, device)?;
                if !matches!(&result.provenance.variant, averaging::WeightVariant::Ema { source, .. } if source.checkpoint_id == checkpoint)
                {
                    return Err(invalid(
                        "EMA manifest disagrees with the verified checkpoint record",
                    )
                    .into());
                }
                result
            }
            Self::Tail {
                paths,
                weights,
                earlier,
                checkpoint,
            } => {
                let result = match averaging::average_checkpoints_with_permit(
                    &paths, weights, device, permit,
                ) {
                    Err(averaging::AveragingError::Permit(error)) => return Err(error),
                    result => result?,
                };
                if !matches!(&result.provenance.variant, averaging::WeightVariant::Tail { sources }
                    if sources.iter().map(|w| w.checkpoint.checkpoint_id).eq(earlier.iter().copied().chain([checkpoint])))
                {
                    return Err(invalid(
                        "tail source manifests disagree with verified checkpoint records",
                    )
                    .into());
                }
                result
            }
        };
        Ok(averaged)
    }
}

fn checkpoint_path(root: &Path, record: &CheckpointRecord) -> Result<PathBuf, CallbackError> {
    let digest: Sha256Digest = record.path_digest.parse()?;
    let path = root.join(digest.to_string());
    require_directory(&path)?;
    Ok(path)
}

fn require_directory(path: &Path) -> io::Result<()> {
    if std::fs::symlink_metadata(path)?.is_dir() {
        Ok(())
    } else {
        Err(invalid("checkpoint path must be a managed directory"))
    }
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}
