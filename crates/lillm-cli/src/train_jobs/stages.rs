use lillm_registry::JobKind;
use lillm_registry::specs::DeviceSelection;
use serde_json::Value;

use super::{Result, invalid};

/// The baseline catalogue does not accept post-training stages.
pub(crate) fn validate_stage(_: &str, kind: JobKind, _: DeviceSelection) -> Result<Value> {
    Err(invalid(format!("stage {} is not wired yet", kind.as_str())))
}
