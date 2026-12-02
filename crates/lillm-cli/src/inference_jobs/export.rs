//! Portable model export and post-training quantisation jobs.

mod artefact;
mod probes;

use std::io;
use std::path::Path;

use jiff::Timestamp;
use lillm_core::config::{ModelConfig, TrainingLoops};
use lillm_inference::bundle::{self, ExportError, VerifiedBundle};
use lillm_inference::capability::{self, ExportTarget, GgufPrecision};
use lillm_inference::{gguf, onnx, quantisation};
use lillm_registry::specs::{ExportDtype, GgufQuantisation, JobSpec, ModelFormat, WeightSelection};
use lillm_registry::{Db, ExportKind, ExportRecord, ExportStatus};
use lillm_train::config::Sha256Digest;
use lillm_train::worker::ChildContext;
use serde_json::{Value, json};
use uuid::Uuid;

use self::artefact::{Build, Evidence, Scratch, exists, install};
use super::source::Source;
use super::{JobResult, check_depth, check_running, db, device, invalid};
use crate::weight_selection::Sources;

/// Recheck the manifest identity and every downloadable member of a verified
/// export without touching its original training checkpoint.
pub(crate) fn verify_published(home: &Path, record: &ExportRecord) -> JobResult {
    if record.status != ExportStatus::Validated {
        return Err(invalid("export has not been validated").into());
    }
    let target = match record.format.as_str() {
        "safe_tensors" => Target::SafeTensors,
        "onnx" => Target::Onnx,
        "gguf" => Target::Gguf(GgufPrecision::F32),
        "packed_safetensors" => Target::Packed(None),
        _ => return Err(invalid("not a supported model export format").into()),
    };
    let proof = Evidence::from_record(record, target)?;
    let root = super::source::managed_dir(home, Path::new("exports"))?;
    proof.verify(&root.join(proof.manifest_sha256.to_string()), || Ok(()))
}

/// Build and independently validate a CPU portable model export.
#[tracing::instrument(skip_all, fields(job_id = %child.job_id()), err)]
pub(crate) async fn export_model(child: ChildContext) -> JobResult {
    let JobSpec::ExportModel {
        export_id,
        checkpoint_id,
        format,
        dtype,
        loops,
        gguf_quantisation,
        ref weights,
    } = child.envelope().spec
    else {
        return Err(invalid("not a model export job").into());
    };
    let target = match format {
        ModelFormat::SafeTensors => Target::SafeTensors,
        ModelFormat::Onnx => Target::Onnx,
        ModelFormat::Gguf => Target::Gguf(match gguf_quantisation.unwrap_or_default() {
            GgufQuantisation::None => GgufPrecision::F32,
            GgufQuantisation::Q8_0 => GgufPrecision::Q8_0,
            GgufQuantisation::Q4KM => GgufPrecision::Q4KM,
        }),
    };
    let request = Request {
        export_id,
        checkpoint_id,
        target,
        loops,
        weights: weights.clone(),
        rejected: (dtype != ExportDtype::F32).then_some("only FP32 portable exports are qualified"),
    };
    execute(child, request).await
}

/// Publish a packed INT8/INT4 copy with matched raw held-out evaluation.
#[tracing::instrument(skip_all, fields(job_id = %child.job_id()), err)]
pub(crate) async fn quantise(child: ChildContext) -> JobResult {
    let JobSpec::Quantise {
        export_id,
        checkpoint_id,
        bits,
        scheme,
    } = &child.envelope().spec
    else {
        return Err(invalid("not a quantisation job").into());
    };
    let precision = match (*bits, scheme.as_str()) {
        (4, "symmetric_int4") => Some(quantisation::Precision::Int4),
        (8, "symmetric_int8") => Some(quantisation::Precision::Int8),
        _ => None,
    };
    let request = Request {
        export_id: *export_id,
        checkpoint_id: *checkpoint_id,
        target: Target::Packed(precision),
        loops: None,
        weights: None,
        rejected: precision
            .is_none()
            .then_some("native PTQ requires symmetric per-tensor INT8 or packed INT4"),
    };
    execute(child, request).await
}

#[derive(Clone, Copy)]
enum Target {
    SafeTensors,
    Onnx,
    Gguf(GgufPrecision),
    Packed(Option<quantisation::Precision>),
}

impl Target {
    fn format(self) -> &'static str {
        match self {
            Self::SafeTensors => "safe_tensors",
            Self::Onnx => "onnx",
            Self::Gguf(_) => "gguf",
            Self::Packed(_) => "packed_safetensors",
        }
    }

    fn filename(self) -> &'static str {
        match self {
            Self::SafeTensors => "model.safetensors",
            Self::Onnx => "model.onnx",
            Self::Gguf(_) => "model.gguf",
            Self::Packed(_) => "packed.safetensors",
        }
    }

    fn depth(self, config: &ModelConfig, requested: Option<u32>) -> JobResult<Option<u32>> {
        // An ONNX Loop graph unrolls an explicitly chosen depth. Native
        // weights keep their topology, so only their probe needs a default.
        let depth = match self {
            Self::SafeTensors | Self::Packed(_) => requested.or_else(|| {
                config.recurrence().map(|r| {
                    let trained = match r.training_loops() {
                        TrainingLoops::Fixed { train_loops } => train_loops,
                        TrainingLoops::Variable { variable_loops } => variable_loops.max,
                    };
                    trained.min(r.max_inference_loops).min(64)
                })
            }),
            _ => requested,
        };
        check_depth(config, depth).map_err(|error| unsupported(error.to_string()))?;
        Ok(depth)
    }
}

struct Request {
    export_id: Uuid,
    checkpoint_id: Uuid,
    target: Target,
    loops: Option<u32>,
    weights: Option<WeightSelection>,
    rejected: Option<&'static str>,
}

async fn execute(mut child: ChildContext, request: Request) -> JobResult {
    let db = db(&child).await?;
    let registry = db.registry();
    let spec_json = serde_json::to_value(&child.envelope().spec)?;
    let mut record = match registry.get_export(request.export_id).await? {
        Some(record) => {
            if record.kind != ExportKind::Model
                || record.format != request.target.format()
                || record.source_checkpoint_id != Some(request.checkpoint_id)
                || record.request_json != spec_json
            {
                return Err(invalid("export id is already bound to another request").into());
            }
            record
        }
        None => {
            let record = ExportRecord {
                id: request.export_id,
                kind: ExportKind::Model,
                format: request.target.format().into(),
                source_checkpoint_id: Some(request.checkpoint_id),
                source_run_ids: Vec::new(),
                request_json: spec_json,
                status: ExportStatus::Running,
                validation_json: None,
                file_path_digest: None,
                file_bytes: None,
                runtime_versions_json: json!({}),
                created_at: Timestamp::now(),
                finished_at: None,
                reason: None,
            };
            check_running(&child)?;
            registry
                .for_attempt(child.claim())
                .insert_export(&record)
                .await?;
            record
        }
    };
    let build = match prepare(&db, &mut child, &request, &mut record).await {
        Ok(Some(build)) => build,
        Ok(None) => return Ok(()),
        Err(error) => {
            record_failure(&db, &child, record, error.as_ref()).await;
            return Err(error);
        }
    };

    // Keep an exact recovery receipt before attempting the filesystem commit.
    // The row is not downloadable until the strict transaction below commits.
    let (path, staged) = match &build {
        Build::New { scratch, path } => (path, Some(scratch.output())),
        Build::Recover { path } => (path, None),
    };
    let publication: JobResult = async {
        check_running(&child)?;
        let registry = registry.for_attempt(child.claim());
        if !registry.update_export(&record).await? {
            return Err(invalid("pending export record disappeared").into());
        }
        let mut completed = record.clone();
        completed.status = ExportStatus::Validated;
        completed.finished_at = Some(Timestamp::now());
        let cancel = child.cancellation_token();
        let published = registry
            .publish_export(&completed, path, || {
                if cancel.is_cancelled() {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "worker stopped"));
                }
                install(staged.as_deref(), path)
            })
            .await?;
        if !published {
            return Err(
                invalid("pending export or verified source changed before publication").into(),
            );
        }
        Ok(())
    }
    .await;
    if let Err(error) = &publication {
        // A commit error does not prove whether SQLite made the export
        // visible. Do not overwrite a validated row with a guessed status.
        match registry.get_export(record.id).await {
            Ok(Some(current)) => record_failure(&db, &child, current, error.as_ref()).await,
            Ok(None) => {}
            Err(error) => tracing::error!(job_id = %child.job_id(), export_id = %record.id, %error,
                "could not read export after publication error"),
        }
    }
    publication
}

async fn record_failure(
    db: &Db,
    child: &ChildContext,
    mut record: ExportRecord,
    error: &(dyn std::error::Error + Send + Sync + 'static),
) {
    if record.status == ExportStatus::Validated {
        return;
    }
    record.status = if is_unsupported(error) {
        ExportStatus::Unsupported
    } else {
        ExportStatus::Failed
    };
    record.finished_at = Some(Timestamp::now());
    record.reason = Some(error.to_string());
    match db
        .registry()
        .for_attempt(child.claim())
        .update_export(&record)
        .await
    {
        Ok(true) => {}
        result => tracing::error!(job_id = %child.job_id(), export_id = %record.id, ?result,
            "could not record export failure"),
    }
}

async fn prepare(
    db: &Db,
    child: &mut ChildContext,
    request: &Request,
    record: &mut ExportRecord,
) -> JobResult<Option<Build>> {
    let device = device(child, true).map_err(|e| unsupported(e.to_string()))?;
    if let Some(reason) = request.rejected {
        return Err(unsupported(reason).into());
    }
    let source = Source::resolve(db, child.home(), request.checkpoint_id).await?;
    let config = &source.manifest.metadata.model;
    let loops = request.target.depth(config, request.loops)?;
    let target = match request.target {
        Target::SafeTensors | Target::Packed(_) => ExportTarget::SafeTensors,
        Target::Onnx => ExportTarget::Onnx { loop_count: loops },
        Target::Gguf(precision) => ExportTarget::Gguf(precision),
    };
    capability::preflight(config, &source.tokenizer, target).map_err(ExportError::from)?;
    let root = artefact::export_root(child.home())?;
    if let Some(digest) = record.file_path_digest.as_deref() {
        let path = root.join(digest.parse::<Sha256Digest>()?.to_string());
        if exists(&path)? {
            child.authorize_step()?;
            let proof = Evidence::from_record(record, request.target)?;
            if proof.checkpoint_sha256 != source.digest {
                return Err(invalid("export receipt and original checkpoint disagree").into());
            }
            proof.verify(&path, || check_running(child))?;
            if record.status == ExportStatus::Validated {
                return Ok(None);
            }
            pending(record);
            return Ok(Some(Build::Recover { path }));
        }
        if record.status == ExportStatus::Validated {
            return Err(invalid(
                "validated export is missing; reconcile its registry record before retry",
            )
            .into());
        }
    }

    let licence = source.licence(db).await?;
    let scratch = Scratch::new(&root, child.attempt_id())?;
    let context = config.shape().context_length;
    let probes = probes::prefixes(context)?;
    let gguf_prompt = if matches!(request.target, Target::Gguf(_)) {
        Some(probes::gguf_prompt(&source.tokenizer, context)?)
    } else {
        None
    };
    let mut held_out = None;
    if matches!(request.target, Target::Packed(_)) {
        child.authorize_step()?;
        let corpus = source.held_out_corpus(db, child.home()).await?;
        held_out = Some(probes::held_out(
            &corpus,
            &source.tokenizer,
            context,
            || check_running(child),
        )?);
    }
    let canonical = match request.target {
        Target::SafeTensors => scratch.output(),
        _ => scratch.canonical(),
    };
    let (model, weight_average) = if let Some(weights) = &request.weights {
        let sources =
            Sources::resolve(child.home(), &db.registry(), &source.record, weights).await?;
        let averaged = sources.load(&device, |_| Ok(child.authorize_step()?))?;
        (
            averaged.model,
            Some(serde_json::to_value(averaged.provenance)?),
        )
    } else {
        child.authorize_step()?;
        (source.load(&device)?, None)
    };
    child.authorize_step()?;
    let canonical_report = bundle::publish(
        &canonical,
        &model,
        &source.tokenizer,
        bundle::Provenance {
            checkpoint_sha256: source.digest.to_string(),
            step: source.manifest.metadata.step,
            metrics_sha256: metrics_digest(&source.record.metrics_json)?,
            weight_average,
            licence,
        },
        &bundle::GenerationConfig {
            max_new_tokens: context.min(3) as u32,
            loop_count: loops,
        },
        &probes,
    )?;
    drop(model);
    child.authorize_step()?;
    let verified = VerifiedBundle::open(&canonical)?;
    let versions =
        json!({"lillm":canonical_report.software_version,"burn":source.manifest.burn_version});
    let output = scratch.output();
    let (primary, versions) = match request.target {
        Target::SafeTensors => (
            verified.manifest().checksums[request.target.filename()].parse()?,
            versions,
        ),
        Target::Onnx => {
            child.authorize_step()?;
            let report = onnx::publish(&output, &verified, loops, &probes, "A")?;
            artefact::move_companions(&canonical, &output)?;
            (
                report.sha256.parse()?,
                with_runtime(versions, "onnx_runtime", report.onnx_runtime),
            )
        }
        Target::Gguf(precision) => {
            let inputs = probes::gguf_inputs(
                gguf_prompt.ok_or_else(|| invalid("missing admitted GGUF probe"))?,
            );
            child.authorize_step()?;
            let report = gguf::publish(&output, &verified, precision, &inputs)?;
            artefact::move_companions(&canonical, &output)?;
            (
                report.sha256.parse()?,
                with_runtime(versions, "llama_cpp", report.llama_cpp),
            )
        }
        Target::Packed(precision) => {
            let precision = precision.ok_or_else(|| invalid("missing admitted PTQ precision"))?;
            let samples = held_out
                .as_ref()
                .ok_or_else(|| invalid("missing held-out PTQ evaluation"))?;
            child.authorize_step()?;
            let report =
                quantisation::publish(&output, &verified, precision, &samples.tokens, loops)?;
            std::fs::rename(&canonical, output.join("source"))?;
            (report.weights_sha256.parse()?, versions)
        }
    };
    child.authorize_step()?;
    let proof = Evidence::collect(
        &output,
        request.target,
        &source,
        &verified,
        primary,
        held_out.map(|x| x.selection),
    )?;
    let path = root.join(proof.manifest_sha256.to_string());
    let exists = exists(&path)?;
    if exists {
        proof.verify(&path, || check_running(child))?;
    }
    record.file_bytes = Some(proof.primary_bytes()?);
    record.file_path_digest = Some(proof.manifest_sha256.to_string());
    record.validation_json = Some(serde_json::to_value(&proof)?);
    record.runtime_versions_json = versions;
    pending(record);
    Ok(Some(if exists {
        Build::Recover { path }
    } else {
        Build::New { scratch, path }
    }))
}

fn pending(record: &mut ExportRecord) {
    record.status = ExportStatus::Running;
    record.reason = None;
    record.finished_at = None;
}

fn metrics_digest(metrics: &Value) -> JobResult<Option<String>> {
    if metrics.is_null() || metrics.as_object().is_some_and(serde_json::Map::is_empty) {
        return Ok(None);
    }
    let mut canonical = metrics.clone();
    canonical.sort_all_objects();
    Ok(Some(
        Sha256Digest::of(&serde_json::to_vec(&canonical)?).to_string(),
    ))
}

fn with_runtime(mut versions: Value, name: &str, version: &str) -> Value {
    versions[name] = version.into();
    versions
}

fn unsupported(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, reason.into())
}

fn is_unsupported(error: &(dyn std::error::Error + Send + Sync + 'static)) -> bool {
    matches!(
        error.downcast_ref::<ExportError>(),
        Some(ExportError::Unsupported(_))
    ) || error
        .downcast_ref::<io::Error>()
        .is_some_and(|e| e.kind() == io::ErrorKind::Unsupported)
}
