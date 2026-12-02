//! Versioned Arrow schemas for event rows and Parquet writer properties.
//!
//! Column order: eight identity columns (`run_id`, `attempt_id`, `stream`,
//! `sequence`, `timestamp`, `elapsed_ms`, `kind`, `schema_version`), then the
//! typed metric columns of [`METRIC_COLUMNS`] (all nullable), then
//! `payload_json`. Null cells mean *unavailable*; no column ever substitutes
//! `0`. See [`crate::events::metrics`] for the payload-to-column rules.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::Array;
use arrow::array::cast::AsArray;
use arrow::array::{
    ArrayRef, BooleanArray, Float32Array, Float64Array, RecordBatch, StringArray, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::{
    DataType, Field, Float32Type, Float64Type, Schema, SchemaRef, UInt16Type, UInt32Type,
    UInt64Type,
};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use super::{EXPORTER_REVISION, ParquetError};
use crate::events::{
    EventError, EventKind, METRIC_COLUMNS, MetricType, MetricValue, PAYLOAD_JSON_COLUMN, RawEvent,
    StreamKind, extract_metric, row_payload, tagged_payload,
};

/// Name of the Arrow schema, also stored as schema metadata.
pub const SCHEMA_NAME: &str = "lillm.events.v4";
const LEGACY_SCHEMAS: [(&str, usize); 3] = [
    ("lillm.events.v1", 34),
    ("lillm.events.v2", 38),
    ("lillm.events.v3", 63),
];

/// Identity column names in order.
pub const IDENTITY_COLUMNS: [&str; 8] = [
    "run_id",
    "attempt_id",
    "stream",
    "sequence",
    "timestamp",
    "elapsed_ms",
    "kind",
    "schema_version",
];

/// Total number of columns.
pub const COLUMN_COUNT: usize = IDENTITY_COLUMNS.len() + METRIC_COLUMNS.len() + 1;

fn arrow_type(ty: MetricType) -> DataType {
    match ty {
        MetricType::UInt16 => DataType::UInt16,
        MetricType::UInt32 => DataType::UInt32,
        MetricType::UInt64 => DataType::UInt64,
        MetricType::Float32 => DataType::Float32,
        MetricType::Float64 => DataType::Float64,
        MetricType::Utf8 => DataType::Utf8,
        MetricType::Boolean => DataType::Boolean,
    }
}

/// The versioned Arrow schema.
pub fn arrow_schema() -> SchemaRef {
    event_schema(SCHEMA_NAME, METRIC_COLUMNS)
}

pub(super) fn schema_by_name(name: &str) -> Option<SchemaRef> {
    if name == SCHEMA_NAME {
        return Some(arrow_schema());
    }
    LEGACY_SCHEMAS
        .iter()
        .find(|(legacy_name, _)| *legacy_name == name)
        .map(|&(_, count)| event_schema(name, &METRIC_COLUMNS[..count]))
}

fn event_schema(name: &str, metrics: &[crate::events::MetricColumn]) -> SchemaRef {
    let mut fields = vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("attempt_id", DataType::Utf8, false),
        Field::new("stream", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("timestamp", DataType::Utf8, false),
        Field::new("elapsed_ms", DataType::UInt64, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("schema_version", DataType::UInt16, false),
    ];
    for column in metrics {
        fields.push(Field::new(column.name, arrow_type(column.ty), true));
    }
    fields.push(Field::new(PAYLOAD_JSON_COLUMN, DataType::Utf8, false));
    let metadata = HashMap::from([("lillm.schema".to_owned(), name.to_owned())]);
    Arc::new(Schema::new(fields).with_metadata(metadata))
}

/// Plain-JSON description of the schema stored in the export manifest:
/// `{"name": "lillm.events.v4", "fields": [{"name", "type", "nullable"}…]}`.
pub fn arrow_schema_json() -> serde_json::Value {
    let schema = arrow_schema();
    let fields: Vec<serde_json::Value> = schema
        .fields()
        .iter()
        .map(|f| {
            serde_json::json!({
                "name": f.name(),
                "type": f.data_type().to_string(),
                "nullable": f.is_nullable(),
            })
        })
        .collect();
    serde_json::json!({ "name": SCHEMA_NAME, "fields": fields })
}

/// Writer properties: Zstandard compression (level 1), row groups bounded by
/// the batch size, exporter provenance in the footer.
pub fn writer_properties(max_batch_rows: usize) -> Result<WriterProperties, ParquetError> {
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
        .set_max_row_group_row_count(Some(max_batch_rows))
        .set_created_by(format!(
            "lillm-telemetry parquet_export {EXPORTER_REVISION}"
        ))
        .set_key_value_metadata(Some(vec![
            KeyValue::new("lillm.schema".to_owned(), SCHEMA_NAME.to_owned()),
            KeyValue::new(
                "lillm.exporter_revision".to_owned(),
                EXPORTER_REVISION.to_owned(),
            ),
        ]))
        .build())
}

/// One exported row in schema order.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// `run_id` (hyphenated UUID).
    pub run_id: String,
    /// `attempt_id` (hyphenated UUID).
    pub attempt_id: String,
    /// `stream` (`metrics`, `hardware`, `samples`).
    pub stream: String,
    /// `sequence`.
    pub sequence: u64,
    /// `timestamp` (RFC 3339 exactly as written in the JSONL record).
    pub timestamp: String,
    /// `elapsed_ms`.
    pub elapsed_ms: u64,
    /// `kind` (snake_case event kind).
    pub kind: String,
    /// `schema_version` of the event envelope.
    pub schema_version: u16,
    /// Metric cells in [`METRIC_COLUMNS`] order.
    pub metrics: Vec<Option<MetricValue>>,
    /// `payload_json`: `{"kind": …, "payload": …}` (lossless).
    pub payload_json: String,
}

impl Row {
    /// Builds the `row_index`-th exported row of `event` (see
    /// [`crate::events::row_count`]) for the stream `stream`.
    pub fn from_event(
        stream: StreamKind,
        event: &RawEvent,
        row_index: usize,
    ) -> Result<Row, ParquetError> {
        let view = row_payload(event.kind, &event.payload, row_index);
        let metric = |source: EventError| ParquetError::Metric {
            sequence: event.sequence,
            kind: event.kind,
            source,
        };
        let metrics = METRIC_COLUMNS
            .iter()
            .map(|column| extract_metric(event.kind, &view, column.name).map_err(metric))
            .collect::<Result<Vec<_>, _>>()?;
        let tagged = serde_json::to_string(&tagged_payload(event.kind, &event.payload))
            .map_err(|source| metric(EventError::Serialize { source }))?;
        Ok(Row {
            run_id: event.run_id.to_string(),
            attempt_id: event.attempt_id.to_string(),
            stream: stream.as_str().to_owned(),
            sequence: event.sequence,
            timestamp: event.timestamp.to_string(),
            elapsed_ms: event.elapsed_ms,
            kind: event.kind.as_str().to_owned(),
            schema_version: event.schema_version,
            metrics,
            payload_json: tagged,
        })
    }

    /// Value of metric column `name`.
    pub fn metric(&self, name: &str) -> Option<&MetricValue> {
        METRIC_COLUMNS
            .iter()
            .position(|c| c.name == name)
            .and_then(|i| self.metrics[i].as_ref())
    }

    /// Whether the row is internally consistent: the tagged payload parses,
    /// its kind matches the `kind` column, and the identity columns are well
    /// formed.
    pub fn is_consistent(&self) -> bool {
        let Ok(tagged) = serde_json::from_str::<serde_json::Value>(&self.payload_json) else {
            return false;
        };
        tagged.get("kind").and_then(|k| k.as_str()) == Some(self.kind.as_str())
            && tagged
                .get("payload")
                .is_some_and(serde_json::Value::is_object)
            && EventKind::ALL.iter().any(|k| k.as_str() == self.kind)
            && StreamKind::ALL.iter().any(|k| k.as_str() == self.stream)
            && self.schema_version == crate::events::SCHEMA_VERSION
            && uuid::Uuid::parse_str(&self.run_id).is_ok()
            && uuid::Uuid::parse_str(&self.attempt_id).is_ok()
    }
}

/// Decodes row `i` of a supported LiLLM event record batch.
pub fn row_at(batch: &RecordBatch, i: usize) -> Result<Row, ParquetError> {
    let decode = |reason: String| ParquetError::Decode { reason };
    let columns = batch.columns();
    // Arrow record batches need not retain file-level metadata. The
    // readback path checks the exact version marker and schema first.
    let metric_count = columns.len().checked_sub(IDENTITY_COLUMNS.len() + 1);
    let Some(metric_count) = metric_count.filter(|&count| {
        count == METRIC_COLUMNS.len()
            || LEGACY_SCHEMAS
                .iter()
                .any(|&(_, legacy_count)| count == legacy_count)
    }) else {
        return Err(decode(format!(
            "unsupported LiLLM column count {}",
            columns.len()
        )));
    };
    let text = |col: usize| -> Result<String, ParquetError> {
        columns[col]
            .as_string_opt::<i32>()
            .filter(|a| !a.is_null(i))
            .map(|a| a.value(i).to_owned())
            .ok_or_else(|| decode(format!("column {col} is not a non-null Utf8 array")))
    };
    let number = |col: usize| -> Result<u64, ParquetError> {
        columns[col]
            .as_primitive_opt::<UInt64Type>()
            .filter(|a| !a.is_null(i))
            .map(|a| a.value(i))
            .ok_or_else(|| decode(format!("column {col} is not a non-null UInt64 array")))
    };
    let schema_version = columns[7]
        .as_primitive_opt::<UInt16Type>()
        .filter(|a| !a.is_null(i))
        .map(|a| a.value(i))
        .ok_or_else(|| decode("schema_version column is not a non-null UInt16 array".to_owned()))?;
    let mut metrics = Vec::with_capacity(METRIC_COLUMNS.len());
    for array in &columns[IDENTITY_COLUMNS.len()..IDENTITY_COLUMNS.len() + metric_count] {
        metrics.push(metric_at(array, i)?);
    }
    metrics.resize(METRIC_COLUMNS.len(), None);
    Ok(Row {
        run_id: text(0)?,
        attempt_id: text(1)?,
        stream: text(2)?,
        sequence: number(3)?,
        timestamp: text(4)?,
        elapsed_ms: number(5)?,
        kind: text(6)?,
        schema_version,
        metrics,
        payload_json: text(IDENTITY_COLUMNS.len() + metric_count)?,
    })
}

fn metric_at(array: &ArrayRef, i: usize) -> Result<Option<MetricValue>, ParquetError> {
    if array.is_null(i) {
        return Ok(None);
    }
    let wrong = || ParquetError::Decode {
        reason: format!("metric column has unexpected type {}", array.data_type()),
    };
    Ok(Some(match array.data_type() {
        DataType::Boolean => {
            MetricValue::Boolean(array.as_boolean_opt().ok_or_else(wrong)?.value(i))
        }
        DataType::UInt16 => MetricValue::UInt16(
            array
                .as_primitive_opt::<UInt16Type>()
                .ok_or_else(wrong)?
                .value(i),
        ),
        DataType::UInt32 => MetricValue::UInt32(
            array
                .as_primitive_opt::<UInt32Type>()
                .ok_or_else(wrong)?
                .value(i),
        ),
        DataType::UInt64 => MetricValue::UInt64(
            array
                .as_primitive_opt::<UInt64Type>()
                .ok_or_else(wrong)?
                .value(i),
        ),
        DataType::Float32 => MetricValue::Float32(
            array
                .as_primitive_opt::<Float32Type>()
                .ok_or_else(wrong)?
                .value(i),
        ),
        DataType::Float64 => MetricValue::Float64(
            array
                .as_primitive_opt::<Float64Type>()
                .ok_or_else(wrong)?
                .value(i),
        ),
        DataType::Utf8 => MetricValue::Utf8(
            array
                .as_string_opt::<i32>()
                .ok_or_else(wrong)?
                .value(i)
                .to_owned(),
        ),
        _ => return Err(wrong()),
    }))
}

/// Accumulates rows and turns them into one record batch of the schema.
#[derive(Default)]
pub struct RowBuffer {
    rows: Vec<Row>,
}

impl RowBuffer {
    /// Number of buffered rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether no row is buffered.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Appends a row.
    pub fn push(&mut self, row: Row) {
        self.rows.push(row);
    }

    /// Consumes the buffered rows into one record batch.
    pub fn take_batch(&mut self, schema: SchemaRef) -> Result<RecordBatch, ParquetError> {
        let rows = std::mem::take(&mut self.rows);
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(COLUMN_COUNT);
        let text = |f: fn(&Row) -> &str| -> ArrayRef {
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|r| Some(f(r)))
                    .collect::<Vec<Option<&str>>>(),
            ))
        };
        columns.push(text(|r| r.run_id.as_str()));
        columns.push(text(|r| r.attempt_id.as_str()));
        columns.push(text(|r| r.stream.as_str()));
        columns.push(Arc::new(UInt64Array::from(
            rows.iter()
                .map(|r| Some(r.sequence))
                .collect::<Vec<Option<u64>>>(),
        )));
        columns.push(text(|r| r.timestamp.as_str()));
        columns.push(Arc::new(UInt64Array::from(
            rows.iter()
                .map(|r| Some(r.elapsed_ms))
                .collect::<Vec<Option<u64>>>(),
        )));
        columns.push(text(|r| r.kind.as_str()));
        columns.push(Arc::new(UInt16Array::from(
            rows.iter()
                .map(|r| Some(r.schema_version))
                .collect::<Vec<Option<u16>>>(),
        )));
        for (j, column) in METRIC_COLUMNS.iter().enumerate() {
            let values: Vec<Option<MetricValue>> =
                rows.iter().map(|r| r.metrics[j].clone()).collect();
            let array: ArrayRef = match column.ty {
                MetricType::Boolean => Arc::new(BooleanArray::from(
                    values
                        .iter()
                        .map(|value| match value {
                            Some(MetricValue::Boolean(value)) => Some(*value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                )),
                MetricType::UInt16 => Arc::new(UInt16Array::from(
                    values
                        .iter()
                        .map(|v| match v {
                            Some(MetricValue::UInt16(v)) => Some(*v),
                            _ => None,
                        })
                        .collect::<Vec<Option<u16>>>(),
                )),
                MetricType::UInt32 => Arc::new(UInt32Array::from(
                    values
                        .iter()
                        .map(|v| match v {
                            Some(MetricValue::UInt32(v)) => Some(*v),
                            _ => None,
                        })
                        .collect::<Vec<Option<u32>>>(),
                )),
                MetricType::UInt64 => Arc::new(UInt64Array::from(
                    values
                        .iter()
                        .map(|v| match v {
                            Some(MetricValue::UInt64(v)) => Some(*v),
                            _ => None,
                        })
                        .collect::<Vec<Option<u64>>>(),
                )),
                MetricType::Float32 => Arc::new(Float32Array::from(
                    values
                        .iter()
                        .map(|v| match v {
                            Some(MetricValue::Float32(v)) => Some(*v),
                            _ => None,
                        })
                        .collect::<Vec<Option<f32>>>(),
                )),
                MetricType::Float64 => Arc::new(Float64Array::from(
                    values
                        .iter()
                        .map(|v| match v {
                            Some(MetricValue::Float64(v)) => Some(*v),
                            _ => None,
                        })
                        .collect::<Vec<Option<f64>>>(),
                )),
                MetricType::Utf8 => Arc::new(StringArray::from(
                    values
                        .iter()
                        .map(|v| match v {
                            Some(MetricValue::Utf8(s)) => Some(s.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<Option<&str>>>(),
                )),
            };
            columns.push(array);
        }
        columns.push(text(|r| r.payload_json.as_str()));
        RecordBatch::try_new(schema, columns).map_err(ParquetError::from)
    }
}
