use std::fmt;

use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, FromRequestParts, Json, Path, Query, Request};
use axum::http::{StatusCode, request::Parts};
use axum::response::{IntoResponse, Response};
use lillm_registry::RegistryError;
use lillm_telemetry::ledger::LedgerError;
use serde::Serialize;
use serde::de::DeserializeOwned;
use utoipa::ToSchema;
use uuid::Uuid;

#[derive(Serialize, ToSchema)]
pub(crate) struct ErrorBody {
    code: &'static str,
    message: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    details: Option<serde_json::Value>,
    request_id: Uuid,
}

/// A rejected job admission. The message is safe to show to a local caller.
#[derive(Debug)]
pub struct AdmissionError {
    status: StatusCode,
    code: &'static str,
    message: &'static str,
    details: Option<serde_json::Value>,
}

impl AdmissionError {
    pub(crate) const fn new(status: StatusCode, code: &'static str, message: &'static str) -> Self {
        Self {
            status,
            code,
            message,
            details: None,
        }
    }

    pub(crate) fn details(mut self, details: serde_json::Value) -> Self {
        self.details = Some(details);
        self
    }

    /// Stable machine-readable error code.
    pub const fn code(&self) -> &'static str {
        self.code
    }

    /// Corresponding HTTP status for this admission outcome.
    pub const fn status_code(&self) -> u16 {
        self.status.as_u16()
    }

    pub(crate) const fn invalid(message: &'static str) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, "validation", message)
    }

    pub(crate) const fn bad(message: &'static str) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", message)
    }

    pub(crate) const fn missing(message: &'static str) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    pub(crate) const fn conflict(code: &'static str, message: &'static str) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    pub(crate) const fn unavailable(code: &'static str, message: &'static str) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, code, message)
    }

    pub(crate) fn internal(error: impl fmt::Display) -> Self {
        tracing::error!(%error, "control-plane operation failed");
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "Control-plane operation failed",
        )
    }
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.message)
    }
}

impl std::error::Error for AdmissionError {}

impl IntoResponse for AdmissionError {
    fn into_response(self) -> Response {
        let request_id = Uuid::now_v7();
        tracing::debug!(%request_id, code = self.code, status = self.status.as_u16(), "request rejected");
        let mut response = (
            self.status,
            Json(ErrorBody {
                code: self.code,
                message: self.message,
                details: self.details,
                request_id,
            }),
        )
            .into_response();
        if let Ok(value) = request_id.to_string().parse() {
            response.headers_mut().insert("x-request-id", value);
        }
        response
    }
}

impl From<RegistryError> for AdmissionError {
    fn from(error: RegistryError) -> Self {
        match error {
            RegistryError::JobNotFound(_) => Self::missing("Job not found"),
            RegistryError::InvalidPage { .. } => Self::invalid("Invalid pagination"),
            RegistryError::InvalidTransition { .. } => Self::conflict(
                "lifecycle_conflict",
                "Operation not permitted in the current state",
            ),
            RegistryError::PrimaryJobConflict(_) | RegistryError::RunNotAdmissible(_) => {
                Self::conflict(
                    "run_conflict",
                    "A different job owns the run or its checkpoint has changed",
                )
            }
            RegistryError::ExportJobConflict(_) => Self::conflict(
                "export_conflict",
                "A different job already targets this export",
            ),
            _ => return Self::internal(error),
        }
        .logged(error)
    }
}

impl From<LedgerError> for AdmissionError {
    fn from(error: LedgerError) -> Self {
        match error {
            LedgerError::Invalid(_) | LedgerError::Unit(_) | LedgerError::ShutdownMargin => {
                Self::invalid("Invalid electricity ledger input")
            }
            LedgerError::InsufficientBudget | LedgerError::ExceedsPlanned => Self::conflict(
                "budget_unavailable",
                "Insufficient available electricity budget",
            ),
            LedgerError::PendingReconciliation
            | LedgerError::MigrationBlocked
            | LedgerError::NoActiveApproval => Self::unavailable(
                "measurement_unavailable",
                "Electricity accounting is unavailable",
            ),
            _ => return Self::internal(error),
        }
        .logged(error)
    }
}

impl AdmissionError {
    fn logged(self, error: impl fmt::Display) -> Self {
        tracing::error!(%error, code = self.code, "control-plane input or prerequisite rejected");
        self
    }
}

pub(crate) type ApiResult<T> = Result<T, AdmissionError>;
pub(crate) type ApiError = AdmissionError;

pub(crate) struct Id<T>(pub T);
pub(crate) struct Params<T>(pub T);
pub(crate) struct Input<T>(pub T);

impl<S: Send + Sync, T: DeserializeOwned + Send> FromRequestParts<S> for Id<T> {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> ApiResult<Self> {
        Path::<T>::from_request_parts(parts, state)
            .await
            .map(|Path(value)| Self(value))
            .map_err(|error| ApiError::bad("Invalid resource identifier").logged(error))
    }
}

impl<S: Send + Sync, T: DeserializeOwned> FromRequestParts<S> for Params<T> {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> ApiResult<Self> {
        Query::<T>::from_request_parts(parts, state)
            .await
            .map(|Query(value)| Self(value))
            .map_err(|error| ApiError::bad("Invalid query parameters").logged(error))
    }
}

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for Input<T> {
    type Rejection = ApiError;

    async fn from_request(request: Request, state: &S) -> ApiResult<Self> {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            Json::<T>::from_request(request, state),
        )
        .await
        .map_err(|_| {
            ApiError::new(
                StatusCode::REQUEST_TIMEOUT,
                "body_timeout",
                "Request body timed out",
            )
        })?
        .map(|Json(value)| Self(value))
        .map_err(|error| {
            // Do not log Serde errors containing echoed string values from request bodies.
            let (code, message) = match &error {
                JsonRejection::JsonDataError(_) => (
                    "validation",
                    "Request JSON fields do not match the contract",
                ),
                JsonRejection::JsonSyntaxError(_) => ("bad_json", "Malformed JSON"),
                JsonRejection::MissingJsonContentType(_) => {
                    ("content_type", "Content-Type must be application/json")
                }
                _ if error.status() == StatusCode::PAYLOAD_TOO_LARGE => {
                    ("body_limit", "Request body exceeds the allowed size")
                }
                _ => ("body_read", "Could not read request body"),
            };
            tracing::debug!(
                code,
                status = error.status().as_u16(),
                "request body rejected"
            );
            ApiError::new(error.status(), code, message)
        })
    }
}

pub(crate) async fn not_found() -> ApiError {
    ApiError::missing("Unknown API route")
}

pub(crate) async fn method_not_allowed() -> ApiError {
    ApiError::new(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        "Method not allowed for this resource",
    )
}
