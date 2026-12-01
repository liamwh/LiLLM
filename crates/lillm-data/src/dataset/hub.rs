//! Hub access seam: a narrow synchronous trait over the Hugging Face Hub with
//! one production implementation built on the official `hf-hub` client.
//!
//! Everything above this seam (bounded retries, size bounds, resumable range
//! downloads, SHA-256 and UTF-8 verification) is hub-agnostic and tested
//! against a local mock server that imitates the Hub API shape.

use std::{path::PathBuf, time::Duration};

use hf_hub::{HFClient, HFError, HFRepository, RepoTypeDataset, repository::files::RepoTreeEntry};
use tokio_stream::StreamExt;

use super::{DatasetError, download::Permit};

pub(crate) const MAX_RANGE_BYTES: u64 = 16 << 20;
pub(crate) const WORK_POLL: Duration = Duration::from_millis(100);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) fn is_commit(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}
/// Metadata for one repository file at a pinned revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubFileInfo {
    /// File size in bytes as reported by the Hub tree/paths-info API.
    pub bytes: u64,
    /// LFS SHA-256 object id when the Hub reports it (see the module notes on `hf-hub` 1.0.0).
    pub lfs_sha256: Option<String>,
    /// ETag of the storage object serving the bytes (the LFS sha256 for plain LFS storage,
    /// an opaque hash for xet-backed storage).
    pub etag: Option<String>,
    /// Commit the storage service resolved for the pinned revision, when reported.
    pub commit_hash: Option<String>,
    /// Xet hash when the Hub serves the file through xet storage.
    pub xet_hash: Option<String>,
}

/// Errors from the hub layer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HubError {
    /// Network, TLS or transport failure (retryable).
    #[error("transport error for {path}: {message}")]
    Transport {
        /// Repository path or endpoint involved.
        path: String,
        /// Underlying message.
        message: String,
    },
    /// The hub answered with a non-success HTTP status.
    #[error("hub returned {code} for {path}: {message}")]
    Status {
        /// Repository path involved.
        path: String,
        /// HTTP status as text (e.g. `503 Service Unavailable`).
        code: String,
        /// Truncated server message.
        message: String,
    },
    /// The hub answered 2xx but the payload does not match the documented shape.
    #[error("invalid hub response for {path}: {message}")]
    InvalidResponse {
        /// Repository path involved.
        path: String,
        /// What was wrong.
        message: String,
    },
}

impl HubError {
    /// Whether a bounded retry can plausibly succeed (transport faults, 408/429/5xx).
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Transport { .. } => true,
            Self::Status { code, .. } => {
                let status = code
                    .split_ascii_whitespace()
                    .next()
                    .and_then(|code| code.parse::<u16>().ok());
                matches!(status, Some(408 | 425 | 429 | 500..=599))
            }
            Self::InvalidResponse { .. } => false,
        }
    }
}

/// Narrow, synchronous view of a pinned Hub repository.
///
/// Implementations must be safe to call from any thread; the production
/// implementation drives its own single-threaded Tokio runtime internally.
pub trait HubFiles: Send + Sync {
    /// Metadata for the repository file `path` at the pinned revision.
    fn file_info(&self, path: &str) -> Result<HubFileInfo, HubError>;
    /// Bytes `[start, end)` of the repository file `path` at the pinned revision.
    /// The returned vector has exactly `end - start` bytes or the call fails.
    fn get_range(&self, path: &str, start: u64, end: u64) -> Result<Vec<u8>, HubError>;

    /// Fetches metadata, letting the caller stop or renew authority while waiting.
    fn file_info_with_permit(
        &self,
        path: &str,
        permit: &mut dyn FnMut() -> Result<(), DatasetError>,
    ) -> Result<HubFileInfo, DatasetError> {
        permit()?;
        Ok(self.file_info(path)?)
    }

    /// Fetches a byte range, letting the caller stop or renew authority while waiting.
    fn get_range_with_permit(
        &self,
        path: &str,
        start: u64,
        end: u64,
        permit: &mut dyn FnMut() -> Result<(), DatasetError>,
    ) -> Result<Vec<u8>, DatasetError> {
        permit()?;
        Ok(self.get_range(path, start, end)?)
    }
}

/// [`HubFiles`] backed by the official `hf-hub` client.
///
/// Hub-side retries are disabled (`retry_max_attempts = 0`) so that the
/// download layer's own bounded retry policy is the only retry loop. The
/// client caches nothing; downloaded bytes land in `$LILLM_HOME/datasets`.
pub struct HfHubFiles {
    repo: HFRepository<RepoTypeDataset>,
    revision: String,
    runtime: tokio::runtime::Runtime,
}

impl std::fmt::Debug for HfHubFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfHubFiles")
            .field("repo", &self.repo)
            .field("revision", &self.revision)
            .finish_non_exhaustive()
    }
}

impl HfHubFiles {
    /// Client for the dataset repository `owner/name` at the immutable commit `revision`.
    ///
    /// `endpoint` overrides `https://huggingface.co` (used by tests to point at a mock
    /// server). `cache_dir` is only a placeholder for the hub client's (disabled) cache.
    pub fn new(
        endpoint: Option<&str>,
        owner: &str,
        name: &str,
        revision: &str,
        cache_dir: impl Into<PathBuf>,
    ) -> Result<Self, HubError> {
        if !is_commit(revision) {
            return Err(HubError::InvalidResponse {
                path: "revision".into(),
                message: "expected a full lowercase Git commit, not a mutable ref".into(),
            });
        }
        let mut builder = HFClient::builder()
            .cache_dir(cache_dir)
            .cache_enabled(false)
            .retry_max_attempts(0)
            .retry_base_delay(Duration::ZERO);
        if let Some(endpoint) = endpoint {
            builder = builder.endpoint(endpoint);
        }
        let client = builder.build().map_err(|e| transport("client", &e))?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| transport("tokio runtime", &e))?;
        Ok(Self {
            repo: client.dataset(owner, name),
            revision: revision.to_string(),
            runtime,
        })
    }

    /// The pinned revision.
    pub fn revision(&self) -> &str {
        &self.revision
    }

    fn request<T, E: From<HubError>>(
        &self,
        path: &str,
        operation: impl Future<Output = Result<T, HubError>>,
        permit: &mut dyn FnMut() -> Result<(), E>,
    ) -> Result<T, E> {
        self.runtime.block_on(async {
            let request = tokio::time::timeout(REQUEST_TIMEOUT, operation);
            tokio::pin!(request);
            let start = tokio::time::Instant::now() + WORK_POLL;
            let mut work = tokio::time::interval_at(start, WORK_POLL);
            work.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    biased;
                    _ = work.tick() => permit()?,
                    result = &mut request => {
                        permit()?;
                        return Ok(result.map_err(|error| transport(path, &error))??);
                    }
                }
            }
        })
    }

    async fn fetch_info(&self, path: &str) -> Result<HubFileInfo, HubError> {
        let revision = &self.revision;
        let entries = self
            .repo
            .get_paths_info()
            .paths(vec![path.to_string()])
            .revision(revision.clone())
            .send()
            .await
            .map_err(|e| hub_error(path, &e))?;
        let Some(RepoTreeEntry::File {
            size,
            lfs,
            xet_hash,
            ..
        }) = entries
            .into_iter()
            .find(|entry| matches!(entry, RepoTreeEntry::File { path: p, .. } if p == path))
        else {
            return Err(HubError::InvalidResponse {
                path: path.to_string(),
                message: "paths-info did not return a file entry".to_string(),
            });
        };
        // The HEAD metadata is informative (commit hash, etag, transport); a hub that
        // omits the optional headers must not block the import.
        let head = self
            .repo
            .get_file_metadata()
            .filepath(path)
            .revision(revision)
            .send()
            .await;
        let head = match head {
            Ok(head) => Some(head),
            Err(e) => {
                tracing::debug!(path, error = %e, "hub HEAD metadata unavailable");
                None
            }
        };
        if let Some(head) = &head
            && (head.commit_hash != *revision || (head.file_size != 0 && head.file_size != size))
        {
            return Err(HubError::InvalidResponse {
                path: path.to_owned(),
                message: "resolve metadata disagrees with the pinned tree".into(),
            });
        }
        Ok(HubFileInfo {
            bytes: size,
            lfs_sha256: lfs.and_then(|lfs| lfs.sha256),
            etag: head.as_ref().map(|h| h.etag.clone()),
            commit_hash: head.as_ref().map(|h| h.commit_hash.clone()),
            xet_hash: xet_hash.or_else(|| head.as_ref().and_then(|h| h.xet_hash.clone())),
        })
    }

    async fn fetch_range(&self, path: &str, start: u64, end: u64) -> Result<Vec<u8>, HubError> {
        if end <= start || end - start > MAX_RANGE_BYTES {
            return Err(HubError::InvalidResponse {
                path: path.to_string(),
                message: format!(
                    "invalid byte range {start}..{end} (maximum {MAX_RANGE_BYTES} bytes)"
                ),
            });
        }
        let revision = &self.revision;
        let expected = usize::try_from(end - start).map_err(|_| HubError::InvalidResponse {
            path: path.to_string(),
            message: "range longer than usize".to_string(),
        })?;
        let (_, stream) = self
            .repo
            .download_file_stream()
            .filename(path)
            .revision(revision)
            .range(start..end)
            .send()
            .await
            .map_err(|e| hub_error(path, &e))?;
        tokio::pin!(stream);
        let mut out: Vec<u8> = Vec::with_capacity(expected);
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| hub_error(path, &e))?;
            if chunk.len() > expected - out.len() {
                return Err(HubError::InvalidResponse {
                    path: path.to_string(),
                    message: format!(
                        "range response is longer than the requested {expected} bytes (server ignored Range?)"
                    ),
                });
            }
            out.extend_from_slice(&chunk);
        }
        if out.len() != expected {
            return Err(HubError::InvalidResponse {
                path: path.to_string(),
                message: format!("short range response: {} of {expected} bytes", out.len()),
            });
        }
        Ok(out)
    }
}

impl HubFiles for HfHubFiles {
    fn file_info(&self, path: &str) -> Result<HubFileInfo, HubError> {
        self.request(path, self.fetch_info(path), &mut || Ok(()))
    }

    fn get_range(&self, path: &str, start: u64, end: u64) -> Result<Vec<u8>, HubError> {
        self.request(path, self.fetch_range(path, start, end), &mut || Ok(()))
    }

    fn file_info_with_permit(
        &self,
        path: &str,
        permit: &mut Permit<'_>,
    ) -> Result<HubFileInfo, DatasetError> {
        self.request(path, self.fetch_info(path), permit)
    }

    fn get_range_with_permit(
        &self,
        path: &str,
        start: u64,
        end: u64,
        permit: &mut Permit<'_>,
    ) -> Result<Vec<u8>, DatasetError> {
        self.request(path, self.fetch_range(path, start, end), permit)
    }
}

fn transport(what: &str, e: &dyn std::fmt::Display) -> HubError {
    HubError::Transport {
        path: what.to_string(),
        message: e.to_string(),
    }
}

/// Maps the hub client's error type onto the seam's three-way classification.
fn hub_error(path: &str, e: &HFError) -> HubError {
    const MAX_MESSAGE: usize = 200;
    match e {
        HFError::Request { source, url } => HubError::Transport {
            path: url.clone().unwrap_or_else(|| path.to_string()),
            message: source.to_string(),
        },
        HFError::Io(source) => HubError::Transport {
            path: path.to_string(),
            message: source.to_string(),
        },
        HFError::Xet { operation, source } => HubError::Transport {
            path: path.to_string(),
            message: format!("xet {operation:?}: {source}"),
        },
        HFError::Http { context } => HubError::Status {
            path: path.to_string(),
            code: context.status.to_string(),
            message: truncate(&context.body, MAX_MESSAGE),
        },
        HFError::RateLimited { context, .. } => HubError::Status {
            path: path.to_string(),
            code: "429 Too Many Requests".to_string(),
            message: truncate(&context.body, MAX_MESSAGE),
        },
        HFError::AuthRequired { context } => HubError::Status {
            path: path.to_string(),
            code: "401 Unauthorized".to_string(),
            message: truncate(&context.body, MAX_MESSAGE),
        },
        HFError::Forbidden { context } => HubError::Status {
            path: path.to_string(),
            code: "403 Forbidden".to_string(),
            message: truncate(&context.body, MAX_MESSAGE),
        },
        HFError::RepoNotFound { repo_id, .. }
        | HFError::RevisionNotFound {
            revision: repo_id, ..
        }
        | HFError::EntryNotFound { path: repo_id, .. } => HubError::Status {
            path: path.to_string(),
            code: "404 Not Found".to_string(),
            message: truncate(repo_id, MAX_MESSAGE),
        },
        other => HubError::InvalidResponse {
            path: path.to_string(),
            message: other.to_string(),
        },
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn retryable_classification() {
        assert!(
            HubError::Transport {
                path: "p".into(),
                message: String::new()
            }
            .is_retryable()
        );
        assert!(
            HubError::Status {
                path: "p".into(),
                code: "503 Service Unavailable".into(),
                message: String::new()
            }
            .is_retryable()
        );
        assert!(
            !HubError::Status {
                path: "p".into(),
                code: "404 Not Found".into(),
                message: String::new()
            }
            .is_retryable()
        );
        assert!(
            !HubError::InvalidResponse {
                path: "p".into(),
                message: String::new()
            }
            .is_retryable()
        );
    }

    #[test]
    fn empty_ranges_are_rejected_locally() {
        let files = HfHubFiles::new(
            Some("http://127.0.0.1:9"),
            "o",
            "n",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            std::env::temp_dir(),
        )
        .unwrap();
        assert!(matches!(
            files.get_range("f", 5, 5),
            Err(HubError::InvalidResponse { .. })
        ));
    }
}
