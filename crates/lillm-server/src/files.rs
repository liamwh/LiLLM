use std::fs::File;
use std::io::{self, Read, Seek};
use std::path::{Component, Path};
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use lillm_registry::ExportStatus;
use rustix::fs::{Mode, OFlags};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::io::AsyncReadExt;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use utoipa::IntoParams;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Params};
use crate::wire::digest;

fn verify_digest(file: &mut File, bytes: u64, expected: &str) -> ApiResult<()> {
    let mut sha = Sha256::new();
    let mut reader = Read::take(&mut *file, bytes);
    let mut buf = [0; 8192];
    loop {
        let count = reader.read(&mut buf).map_err(ApiError::internal)?;
        if count == 0 {
            break;
        }
        sha.update(&buf[..count]);
    }
    if reader.limit() != 0 || hex::encode(sha.finalize()) != expected {
        return Err(ApiError::conflict(
            "export_integrity",
            "Published export checksum does not match the registry",
        ));
    }
    file.rewind().map_err(ApiError::internal)
}

/// The FD anchors each open even if a directory is renamed during the request.
#[derive(Clone)]
pub(crate) struct Root(Arc<File>);

impl Root {
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        let dir = rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        Ok(Self(Arc::new(File::from(dir))))
    }

    pub(crate) fn file(&self, path: &Path) -> io::Result<File> {
        let mut path = path.components().peekable();
        let mut dir: Option<File> = None;
        while let Some(Component::Normal(name)) = path.next() {
            let parent = dir.as_ref().unwrap_or(&self.0);
            let base = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
            if path.peek().is_none() {
                let fd = rustix::fs::openat(parent, name, base, Mode::empty())?;
                let file = File::from(fd);
                return if file.metadata()?.is_file() {
                    Ok(file)
                } else {
                    Err(io::Error::from(io::ErrorKind::NotFound))
                };
            }
            dir = Some(File::from(rustix::fs::openat(
                parent,
                name,
                base | OFlags::DIRECTORY,
                Mode::empty(),
            )?));
        }
        Err(io::Error::from(io::ErrorKind::NotFound))
    }
}

pub(crate) fn open_studio(path: &Path) -> io::Result<Root> {
    let root = Root::open(path)?;
    root.file(Path::new("index.html"))?;
    Ok(root)
}

pub(crate) fn missing_file(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound
        || error.raw_os_error().is_some_and(|code| {
            code == rustix::io::Errno::LOOP.raw_os_error()
                || code == rustix::io::Errno::NOTDIR.raw_os_error()
        })
}

pub(crate) async fn blocking<T: Send + 'static>(
    state: &crate::State,
    task: impl FnOnce() -> ApiResult<T> + Send + 'static,
) -> ApiResult<T> {
    let limit = state
        .io
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::unavailable("io_busy", "File readers are busy"))?;
    tokio::task::spawn_blocking(move || {
        let _limit = limit;
        task()
    })
    .await
    .map_err(ApiError::internal)?
}

fn serve_file(
    file: File,
    length: u64,
    head: bool,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> ApiResult<Response> {
    let body = if head {
        Body::empty()
    } else {
        let (sender, receiver) = mpsc::channel::<io::Result<Bytes>>(2);
        tokio::spawn(async move {
            let _permit = permit;
            let mut reader = tokio::fs::File::from_std(file).take(length);
            loop {
                let Ok(slot) = sender.reserve().await else {
                    break;
                };
                let mut bytes = vec![0; 64 * 1024];
                match reader.read(&mut bytes).await {
                    Ok(0) if reader.limit() == 0 => break,
                    Ok(0) => {
                        slot.send(Err(io::Error::from(io::ErrorKind::UnexpectedEof)));
                        break;
                    }
                    Ok(count) => {
                        bytes.truncate(count);
                        slot.send(Ok(Bytes::from(bytes)));
                    }
                    Err(error) => {
                        tracing::warn!(%error, "file stream ended early");
                        slot.send(Err(error));
                        break;
                    }
                }
            }
        });
        Body::from_stream(ReceiverStream::new(receiver))
    };
    let mut response = body.into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(length));
    Ok(response)
}

fn static_type(path: &str) -> Option<&'static str> {
    Some(match path.rsplit_once('.')?.1 {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" | "webmanifest" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "webp" => "image/webp",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "txt" => "text/plain; charset=utf-8",
        "wasm" => "application/wasm",
        _ => return None,
    })
}

pub(crate) async fn studio(
    State(state): State<crate::State>,
    request: Request,
) -> ApiResult<Response> {
    let path = request.uri().path();
    if path == "/api" || path.starts_with("/api/") || path.starts_with("/api%") {
        return Err(crate::errors::not_found().await);
    }
    let Some(root) = state.studio.clone() else {
        return Err(ApiError::missing("Studio assets are not installed"));
    };
    let head = request.method() == Method::HEAD;
    if request.method() != Method::GET && !head {
        return Err(crate::errors::method_not_allowed().await);
    }
    let relative = path.strip_prefix('/').unwrap_or(path).trim_end_matches('/');
    if !relative.is_empty()
        && relative.split('/').any(|segment| {
            segment.is_empty()
                || segment.starts_with('.')
                || !segment
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        })
    {
        return Err(ApiError::missing("Studio file not found"));
    }
    let extension = static_type(relative);
    let studio_route = !relative
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .contains('.')
        && !relative.starts_with('_');
    let (path, content_type) = match extension {
        Some(content_type) => (relative.to_owned(), content_type),
        None if studio_route => ("index.html".into(), "text/html; charset=utf-8"),
        None => return Err(ApiError::missing("Studio file not found")),
    };
    let permit = state.streams.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("reader_limit", "Too many active file or event streams")
    })?;
    let (file, length) = blocking(&state, move || {
        let file = root.file(Path::new(&path)).map_err(|error| {
            if missing_file(&error) {
                ApiError::missing("Studio file not found")
            } else {
                ApiError::internal(error)
            }
        })?;
        let length = file.metadata().map_err(ApiError::internal)?.len();
        Ok((file, length))
    })
    .await?;
    let mut response = serve_file(file, length, head, permit)?;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response.headers_mut().insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"));
    Ok(response)
}

#[derive(Deserialize, IntoParams)]
#[serde(deny_unknown_fields)]
#[into_params(parameter_in = Query)]
pub(crate) struct ExportDownload {
    /// Omit for the primary artefact. Sidecars must appear in its verified inventory.
    member: Option<String>,
}

fn primary_file(format: &str) -> Option<&'static str> {
    Some(match format {
        "parquet" => "metrics.parquet",
        "safe_tensors" | "safetensors" => "model.safetensors",
        "onnx" => "model.onnx",
        "gguf" => "model.gguf",
        "packed_safetensors" => "packed.safetensors",
        _ => return None,
    })
}

fn sidecar(format: &str, member: &str) -> bool {
    const BUNDLE: &[&str] = &[
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_manifest.json",
        "generation_config.json",
        "README.md",
        "manifest.json",
    ];
    const EXTERNAL: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_manifest.json",
        "generation_config.json",
        "manifest.json",
    ];
    match format {
        "safe_tensors" | "safetensors" => BUNDLE.contains(&member),
        "onnx" | "gguf" => EXTERNAL.contains(&member),
        "packed_safetensors" => {
            member == "manifest.json"
                || member
                    .strip_prefix("source/")
                    .is_some_and(|name| BUNDLE.contains(&name))
        }
        "parquet" => member == "manifest.json",
        _ => false,
    }
}

#[utoipa::path(get, path = "/exports/{id}/download", params(("id" = Uuid, Path), ExportDownload),
    responses((status = 200, description = "Registry-validated artefact", content_type = "application/octet-stream"),
    (status = 404, body = ErrorBody), (status = 409, body = ErrorBody)))]
pub(crate) async fn download(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Params(query): Params<ExportDownload>,
    method: Method,
) -> ApiResult<Response> {
    let record = state
        .db
        .registry()
        .get_export(id)
        .await?
        .ok_or_else(|| ApiError::missing("Export not found"))?;
    let Some(path_digest) = record.file_path_digest.filter(|text| digest(text)) else {
        return Err(ApiError::conflict(
            "export_unavailable",
            "No validated artefact is published",
        ));
    };
    if record.status != ExportStatus::Validated || record.validation_json.is_none() {
        return Err(ApiError::conflict(
            "export_unavailable",
            "No validated artefact is published",
        ));
    }
    let primary = primary_file(&record.format).ok_or_else(|| {
        ApiError::conflict(
            "export_format",
            "This export has no supported download format",
        )
    })?;
    let filename = query.member.unwrap_or_else(|| primary.to_owned());
    let files = record
        .validation_json
        .as_ref()
        .and_then(|value| value.get("files"));
    let listed = files.and_then(|files| files.get(&filename));
    let entry = listed.and_then(|entry| {
        let bytes = entry.get("bytes")?.as_u64()?;
        let sha = entry.get("sha256")?.as_str().filter(|sha| digest(sha))?;
        Some((bytes, sha.to_owned()))
    });
    let (expected_bytes, expected_sha) = if filename == primary {
        let bytes = record.file_bytes.ok_or_else(invalid_export_receipt)?;
        match entry {
            Some((size, sha)) if size == bytes => (bytes, Some(sha)),
            _ => return Err(invalid_export_receipt()),
        }
    } else {
        if !sidecar(&record.format, &filename) || listed.is_none() {
            return Err(ApiError::missing("Export member not found"));
        }
        let (size, sha) = entry.ok_or_else(invalid_export_receipt)?;
        (size, Some(sha))
    };
    if filename == "manifest.json" && expected_sha.as_deref() != Some(&path_digest) {
        return Err(invalid_export_receipt());
    }
    let attachment = filename.rsplit('/').next().unwrap_or(&filename).to_owned();
    let permit = state.streams.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("reader_limit", "Too many active file or event streams")
    })?;
    let root = state.root.clone();
    let (file, length) = blocking(&state, move || {
        let path = Path::new("exports").join(path_digest).join(filename);
        let mut file = root.file(&path).map_err(|error| {
            if missing_file(&error) {
                ApiError::missing("Published export file not found")
            } else {
                ApiError::internal(error)
            }
        })?;
        let length = file.metadata().map_err(ApiError::internal)?.len();
        if length != expected_bytes {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "export_integrity",
                "Published export size does not match the registry",
            ));
        }
        if let Some(sha) = expected_sha {
            verify_digest(&mut file, length, &sha)?;
        }
        Ok((file, length))
    })
    .await?;
    let mut response = serve_file(file, length, method == Method::HEAD, permit)?;
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&format!("attachment; filename=\"{attachment}\""))
            .map_err(ApiError::internal)?,
    );
    Ok(response)
}

fn invalid_export_receipt() -> ApiError {
    ApiError::conflict(
        "export_integrity",
        "Published export inventory does not match the registry",
    )
}
