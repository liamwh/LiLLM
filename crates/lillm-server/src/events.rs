mod contract;

use std::collections::VecDeque;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use jiff::Timestamp;
use lillm_registry::{JobFilter, Page};
use lillm_telemetry::events::{EventKind, RawEvent, StreamId, StreamKind};
use lillm_telemetry::jsonl::{EventReader, SeqRange};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Params};
use crate::files::{Root, blocking, missing_file};
use crate::guard::single;
use crate::wire::redact;

const MAX_REPLAY: usize = 512;
const BATCH: usize = 16;
const POLL: Duration = Duration::from_millis(500);
const MAX_LOG_BYTES: u64 = 128 * 1024 * 1024;
const MAX_READERS: usize = 8;

#[derive(Default)]
pub(crate) struct Readers(Mutex<VecDeque<(StreamId, Arc<Log>)>>);

struct Log {
    reader: EventReader,
    // EventReader reopens this descriptor path to obtain independent cursors.
    _pin: File,
}

impl Readers {
    fn open(&self, root: &Root, path: &Path, id: StreamId) -> ApiResult<Arc<Log>> {
        {
            let mut recent = self.0.lock().map_err(ApiError::internal)?;
            if let Some(position) = recent.iter().position(|(key, _)| *key == id)
                && let Some(entry) = recent.remove(position)
            {
                let result = entry.1.clone();
                recent.push_front(entry);
                return Ok(result);
            }
        }
        let file = root.file(path).map_err(|error| {
            if missing_file(&error) {
                ApiError::missing("Event stream has not been published")
            } else {
                ApiError::internal(error)
            }
        })?;
        let bytes = file.metadata().map_err(ApiError::internal)?.len();
        if bytes > MAX_LOG_BYTES {
            return Err(ApiError::unavailable(
                "log_size_limit",
                "Event stream exceeds the HTTP reader size limit",
            ));
        }
        #[cfg(target_os = "linux")]
        let descriptor_path = {
            use std::os::fd::AsRawFd;
            PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
        };
        #[cfg(not(target_os = "linux"))]
        let descriptor_path: PathBuf = return Err(ApiError::unavailable(
            "reader_unavailable",
            "Descriptor-pinned event reads are not supported on this platform",
        ));
        let reader = EventReader::open_stream(descriptor_path, id).map_err(log_error)?;
        let result = Arc::new(Log { reader, _pin: file });
        let mut recent = self.0.lock().map_err(ApiError::internal)?;
        if let Some((_, existing)) = recent.iter().find(|(key, _)| *key == id) {
            return Ok(existing.clone());
        }
        if recent.len() >= MAX_READERS {
            recent.pop_back();
        }
        recent.push_front((id, result.clone()));
        Ok(result)
    }
}

fn log_error(error: lillm_telemetry::jsonl::JsonlError) -> ApiError {
    tracing::error!(%error, "event log did not pass validation");
    ApiError::conflict("event_integrity", "Event stream did not pass verification")
}

#[derive(ToSchema)]
#[allow(dead_code)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Kind {
    Lifecycle,
    TrainStep,
    TrainAggregate,
    Stress,
    Validation,
    Sample,
    GradientSummary,
    ActivationSummary,
    Checkpoint,
    Failure,
    Hardware,
    EnergyReference,
    RolloutSummary,
    Benchmark,
    PostTrainMetrics,
    RecurrenceDiagnostics,
    Resume,
    JobProgress,
    Inspect,
}

#[derive(ToSchema)]
#[allow(dead_code)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Stream {
    Metrics,
    Hardware,
    Samples,
}

#[derive(Serialize, ToSchema)]
struct EventHeaders {
    schema_version: u16,
    run_id: Uuid,
    attempt_id: Uuid,
    sequence: u64,
    #[schema(value_type = String)]
    timestamp: Timestamp,
    elapsed_ms: u64,
}

/// Canonical versioned telemetry envelope; payload is selected by `kind`.
#[derive(Serialize)]
struct TelemetryEvent {
    #[serde(flatten)]
    headers: EventHeaders,
    kind: EventKind,
    payload: Value,
}

impl From<RawEvent> for TelemetryEvent {
    fn from(raw: RawEvent) -> Self {
        Self {
            headers: EventHeaders {
                schema_version: raw.schema_version,
                run_id: raw.run_id,
                attempt_id: raw.attempt_id,
                sequence: raw.sequence,
                timestamp: raw.timestamp,
                elapsed_ms: raw.elapsed_ms,
            },
            kind: raw.kind,
            payload: if raw.kind == EventKind::Failure {
                json!({"message":"Worker reported a failure; see local worker logs"})
            } else {
                redact(raw.payload)
            },
        }
    }
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct StreamQuery {
    run_id: Option<Uuid>,
    job_id: Option<Uuid>,
    attempt_id: Option<Uuid>,
    #[param(value_type = Option<Stream>)]
    stream: Option<StreamKind>,
    #[param(value_type = Option<Kind>)]
    kind: Option<EventKind>,
    /// Sequence to start strictly after. Omit to receive at most the last 512 records.
    after: Option<u64>,
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct SnapshotQuery {
    run_id: Option<Uuid>,
    job_id: Option<Uuid>,
    attempt_id: Option<Uuid>,
    #[param(value_type = Option<Stream>)]
    stream: Option<StreamKind>,
    /// Watermark query lower bound, exclusive. Omit for a latest-page snapshot.
    after: Option<u64>,
    /// Watermark query upper bound, inclusive.
    through: Option<u64>,
    limit: Option<usize>,
}

#[derive(Clone, Copy)]
struct Target {
    run: Option<Uuid>,
    job: Option<Uuid>,
    attempt: Option<Uuid>,
    stream: StreamKind,
}

impl Target {
    fn snapshot_url(self, id: StreamId) -> String {
        let selector = match self.job {
            Some(job) => format!("job_id={job}"),
            None => format!("run_id={}", id.run_id),
        };
        format!(
            "/api/v1/events/snapshot?{selector}&attempt_id={}&stream={}",
            id.attempt_id, id.stream
        )
    }
}

fn attempt(job: &lillm_registry::JobRecord) -> Option<Uuid> {
    job.progress_json
        .get("attempt_id")
        .and_then(Value::as_str)
        .and_then(|id| id.parse().ok())
}

async fn open(state: &crate::State, target: Target) -> ApiResult<(StreamId, Arc<Log>)> {
    let (parent, identity, attempt_id) = match (target.run, target.job) {
        (None, Some(job_id)) => {
            let job = crate::jobs::job(&state.db, job_id).await?;
            let attempt_id = target.attempt.or_else(|| attempt(&job));
            match job.run_id {
                None => ("jobs", job_id, attempt_id),
                Some(run) => ("runs", run, attempt_id),
            }
        }
        (Some(run), None) => {
            state
                .db
                .registry()
                .get_run(run)
                .await?
                .ok_or_else(|| ApiError::missing("Run not found"))?;
            let latest = if target.attempt.is_some() {
                target.attempt
            } else {
                let mut offset = 0;
                let filter = JobFilter {
                    run_id: Some(run),
                    ..Default::default()
                };
                let mut latest = None;
                loop {
                    let jobs = state
                        .db
                        .jobs()
                        .list(filter.clone(), Page::new(Page::MAX_LIMIT, offset)?)
                        .await?;
                    if let Some(newest) = jobs.iter().rev().find_map(attempt) {
                        latest = Some(newest);
                    }
                    if jobs.len() < Page::MAX_LIMIT as usize {
                        break;
                    }
                    offset += u64::from(Page::MAX_LIMIT);
                    if offset >= 10_000 {
                        return Err(ApiError::bad("Specify an attempt ID for this run"));
                    }
                }
                latest
            };
            ("runs", run, latest)
        }
        _ => return Err(ApiError::bad("Specify exactly one run_id or job_id")),
    };
    let attempt_id =
        attempt_id.ok_or_else(|| ApiError::missing("No attempt has published an event stream"))?;
    let stream = StreamId::new(identity, attempt_id, target.stream);
    let path = Path::new(parent)
        .join(identity.to_string())
        .join("attempts")
        .join(attempt_id.to_string())
        .join(stream.stream.file_name());
    let cloned = state.clone();
    let log = blocking(state, move || {
        cloned.readers.open(&cloned.root, &path, stream)
    })
    .await?;
    Ok((stream, log))
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Snapshot {
    schema_version: u16,
    stream_watermark: u64,
    next_after: u64,
    #[schema(value_type = Vec<contract::TelemetryEvent>)]
    items: Vec<TelemetryEvent>,
}

#[utoipa::path(get, path = "/events/snapshot", params(SnapshotQuery),
    responses((status = 200, body = Snapshot), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody)))]
pub(crate) async fn snapshot(
    State(state): State<crate::State>,
    Params(query): Params<SnapshotQuery>,
) -> ApiResult<Json<Snapshot>> {
    let limit = query.limit.unwrap_or(100);
    if !(1..=MAX_REPLAY).contains(&limit) {
        return Err(ApiError::invalid(
            "Event page limit must be within 1 to 512",
        ));
    }
    let target = Target {
        run: query.run_id,
        job: query.job_id,
        attempt: query.attempt_id,
        stream: query.stream.unwrap_or(StreamKind::Metrics),
    };
    let (_, log) = open(&state, target).await?;
    blocking(&state, move || {
        let watermark = latest(&log)?;
        let through = query.through.unwrap_or(watermark).min(watermark);
        let after = query
            .after
            .unwrap_or_else(|| through.saturating_sub(limit as u64));
        if after > through {
            return Err(ApiError::conflict(
                "event_cursor",
                "Cursor is beyond the requested watermark",
            ));
        }
        let rows = if after == through {
            Vec::new()
        } else {
            log.reader
                .read(SeqRange::upto(after + 1, through), limit)
                .map_err(log_error)?
        };
        let next_after = if rows.len() < limit {
            through
        } else {
            rows.last().map_or(after, |event| event.sequence)
        };
        Ok(Json(Snapshot {
            schema_version: 1,
            stream_watermark: watermark,
            next_after,
            items: rows.into_iter().map(Into::into).collect(),
        }))
    })
    .await
}

fn latest(log: &Log) -> ApiResult<u64> {
    if log._pin.metadata().map_err(ApiError::internal)?.len() > MAX_LOG_BYTES {
        return Err(ApiError::unavailable(
            "log_size_limit",
            "Event stream exceeds the HTTP reader size limit",
        ));
    }
    log.reader.last_sequence_result().map_err(log_error)
}

struct Cursor {
    attempt: Option<Uuid>,
    sequence: u64,
}

fn cursor(header: Option<&str>, fallback: Option<u64>) -> ApiResult<Option<Cursor>> {
    let error =
        || ApiError::bad("Last-Event-ID must be attempt UUID and sequence, separated by a colon");
    if let Some((attempt, sequence)) = header.and_then(|id| id.split_once(':')) {
        Ok(Some(Cursor {
            attempt: Some(attempt.parse().map_err(|_| error())?),
            sequence: sequence.parse().map_err(|_| error())?,
        }))
    } else if let Some(sequence) = header {
        Ok(Some(Cursor {
            attempt: None,
            sequence: sequence.parse().map_err(|_| error())?,
        }))
    } else {
        Ok(fallback.map(|sequence| Cursor {
            attempt: None,
            sequence,
        }))
    }
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Resync {
    reason: &'static str,
    snapshot_url: String,
    stream_watermark: u64,
}

#[derive(ToSchema)]
#[allow(dead_code)]
#[serde(untagged)]
pub(crate) enum StreamMessage {
    Telemetry(Box<contract::TelemetryEvent>),
    Resync(Resync),
}

async fn send(
    sender: &mpsc::Sender<Result<Event, std::convert::Infallible>>,
    event: Event,
) -> bool {
    tokio::time::timeout(Duration::from_secs(15), sender.send(Ok(event)))
        .await
        .is_ok_and(|result| result.is_ok())
}

async fn resync(sender: &mpsc::Sender<Result<Event, std::convert::Infallible>>, details: Resync) {
    match Event::default().event("resync").json_data(details) {
        Ok(event) => {
            send(sender, event).await;
        }
        Err(error) => tracing::error!(%error, "could not encode resync event"),
    }
}

#[utoipa::path(get, path = "/events", params(StreamQuery, ("Last-Event-ID" = Option<String>, Header)),
    description = "Event types `telemetry` (canonical envelope) and `resync` (snapshot location). Heartbeats are SSE comments. The cursor identifies the attempt and sequence; reconnecting never restarts the job.",
    responses((status = 200, body = StreamMessage, content_type = "text/event-stream"), (status = 400, body = ErrorBody),
        (status = 404, body = ErrorBody), (status = 409, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn subscribe(
    State(state): State<crate::State>,
    headers: HeaderMap,
    Params(query): Params<StreamQuery>,
) -> ApiResult<Response> {
    let cursor = cursor(single(&headers, "last-event-id")?, query.after)?;
    let target = Target {
        run: query.run_id,
        job: query.job_id,
        attempt: query.attempt_id,
        stream: query.stream.unwrap_or(StreamKind::Metrics),
    };
    let permit = state.streams.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("reader_limit", "Too many active file or event streams")
    })?;
    let (id, log) = open(&state, target).await?;
    let io_log = log.clone();
    let watermark = blocking(&state, move || latest(&io_log)).await?;
    let snapshot_url = target.snapshot_url(id);
    let mut after = cursor.as_ref().map_or_else(
        || watermark.saturating_sub(MAX_REPLAY as u64),
        |cursor| cursor.sequence,
    );
    if cursor.as_ref().is_some_and(|cursor| {
        cursor
            .attempt
            .is_some_and(|attempt| attempt != id.attempt_id)
    }) || after > watermark
        || watermark.saturating_sub(after) > MAX_REPLAY as u64
    {
        return Err(ApiError::conflict(
            "event_gap",
            "Event cursor requires a snapshot before reconnecting",
        )
        .details(json!({"snapshot_url": snapshot_url, "stream_watermark": watermark})));
    }
    let (sender, receiver) = mpsc::channel(16);
    tokio::spawn(async move {
        let _permit = permit;
        loop {
            if sender.is_closed() {
                return;
            }
            let io_log = log.clone();
            let result = blocking(&state, move || {
                let watermark = latest(&io_log)?;
                let rows =
                    if after > watermark || watermark.saturating_sub(after) > MAX_REPLAY as u64 {
                        None
                    } else if watermark == after {
                        Some(Vec::new())
                    } else {
                        Some(
                            io_log
                                .reader
                                .read(SeqRange::upto(after + 1, watermark), BATCH)
                                .map_err(log_error)?,
                        )
                    };
                Ok((watermark, rows))
            })
            .await;
            match result {
                Ok((watermark, Some(rows))) => {
                    let count = rows.len();
                    for row in rows {
                        after = row.sequence;
                        if query.kind.is_none_or(|kind| row.kind == kind) {
                            let event = Event::default()
                                .id(format!("{}:{after}", id.attempt_id))
                                .event("telemetry")
                                .json_data(TelemetryEvent::from(row));
                            match event {
                                Ok(event) => {
                                    if !send(&sender, event).await {
                                        return;
                                    }
                                }
                                Err(error) => {
                                    tracing::error!(%error, "could not encode telemetry event");
                                    return;
                                }
                            }
                        }
                    }
                    if count == BATCH {
                        continue;
                    }
                    after = watermark;
                }
                Ok((watermark, None)) => {
                    resync(
                        &sender,
                        Resync {
                            reason: "event_gap",
                            snapshot_url,
                            stream_watermark: watermark,
                        },
                    )
                    .await;
                    return;
                }
                Err(error) if error.code() == "io_busy" => {}
                Err(error) => {
                    resync(
                        &sender,
                        Resync {
                            reason: "stream_unavailable",
                            snapshot_url,
                            stream_watermark: after,
                        },
                    )
                    .await;
                    tracing::warn!(%error, "closing event stream");
                    return;
                }
            }
            tokio::select! { () = sender.closed() => return, () = tokio::time::sleep(POLL) => {} }
        }
    });
    let mut response = Sse::new(ReceiverStream::new(receiver))
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(10))
                .text("heartbeat"),
        )
        .into_response();
    response
        .headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    Ok(response)
}
