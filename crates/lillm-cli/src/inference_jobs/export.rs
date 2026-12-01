//! Portable model export and post-training quantisation jobs.
//!
//! Not yet wired to the worker: these operations need staged, independently
//! validated publication and fenced registry updates before any artefact is
//! downloadable. Until then the handlers reject explicitly, so a queued job
//! fails with a precise reason instead of producing an unverified export.

use lillm_train::worker::ChildContext;

use super::{JobResult, invalid};

/// Export a checkpoint to SafeTensors, ONNX or GGUF. Not implemented yet.
pub(crate) async fn export_model(child: ChildContext) -> JobResult {
    let _ = child;
    Err(invalid("model export is not wired into the worker yet").into())
}

/// Publish a packed INT8/INT4 copy of a checkpoint. Not implemented yet.
pub(crate) async fn quantise(child: ChildContext) -> JobResult {
    let _ = child;
    Err(invalid("quantisation is not wired into the worker yet").into())
}
