//! Resumable, bounded and verified downloads over the [`HubFiles`] seam.
//!
//! Each file is fetched with HTTP byte ranges into `<dest>.part`, resumed from
//! whatever a previous (interrupted) run already wrote, then verified against
//! the pinned SHA-256 before being renamed into place.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use sha2::{Digest, Sha256};

use super::{DatasetError, FileRecord, fsutil, hub::HubFiles};

pub use super::prepare::{import_tinystories_with_permit, verify_tinystories_with_permit};

pub(crate) type Permit<'a> = dyn FnMut() -> Result<(), DatasetError> + 'a;

pub(crate) fn unrestricted() -> Result<(), DatasetError> {
    Ok(())
}

/// Default range request size (8 MiB).
pub const DEFAULT_CHUNK_BYTES: u64 = 8 << 20;
/// Default retries per request after the first attempt.
pub const DEFAULT_MAX_RETRIES: u32 = 5;
/// Default upper bound on a single file (4 GiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 4 << 30;
/// Default base delay between retries (doubled per attempt, capped at 30 s).
pub const DEFAULT_RETRY_BACKOFF: Duration = Duration::from_millis(500);
/// Longest wait between two attempts.
pub const MAX_RETRY_BACKOFF: Duration = Duration::from_secs(30);

/// Knobs of the download layer. Defaults are tuned for multi-gigabyte files
/// over a residential connection; tests use zero backoff and few retries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadPolicy {
    /// Bytes per range request.
    pub chunk_bytes: u64,
    /// Retries per request after the first failed attempt.
    pub max_retries: u32,
    /// Files larger than this are rejected before any byte is fetched.
    pub max_file_bytes: u64,
    /// Base delay before the first retry (doubles per attempt).
    pub retry_backoff: Duration,
}

impl Default for DownloadPolicy {
    fn default() -> Self {
        Self {
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            max_retries: DEFAULT_MAX_RETRIES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            retry_backoff: DEFAULT_RETRY_BACKOFF,
        }
    }
}

/// Progress of one file download.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Repository path of the file.
    pub file: String,
    /// Bytes on disk so far (including bytes resumed from a previous run).
    pub bytes_done: u64,
    /// Total bytes of the file.
    pub bytes_total: u64,
}

/// Outcome of a verified download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadedFile {
    /// Final path of the verified file.
    pub path: PathBuf,
    /// Size in bytes.
    pub bytes: u64,
    /// SHA-256 computed over the final file (equal to the pinned digest).
    pub sha256: String,
    /// Bytes that were already present when this run started (0 = full download).
    pub resumed_from: u64,
}

/// Downloads `record` from the hub into `dest`, resuming a previous partial
/// download and verifying the pinned size and SHA-256.
///
/// A `dest` that already exists and verifies is left untouched (idempotent
/// re-import). A partial file is extended with `Range` requests of
/// `policy.chunk_bytes`; every request is retried at most `policy.max_retries`
/// times with exponential backoff. The final file is hashed in a streaming
/// pass and published only when the digest matches.
///
/// The destination directory and its parents must be controlled by the local
/// dataset store. Concurrent importers of one destination use an advisory lock.
pub fn download_verified(
    hub: &dyn HubFiles,
    record: &FileRecord,
    dest: &Path,
    policy: &DownloadPolicy,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<DownloadedFile, DatasetError> {
    download_verified_with_permit(hub, record, dest, policy, progress, &mut unrestricted)
}

pub(crate) fn download_verified_with_permit(
    hub: &dyn HubFiles,
    record: &FileRecord,
    dest: &Path,
    policy: &DownloadPolicy,
    progress: &mut dyn FnMut(DownloadProgress),
    permit: &mut Permit<'_>,
) -> Result<DownloadedFile, DatasetError> {
    permit()?;
    if fsutil::parse_digest32(&record.sha256).is_none() {
        return Err(DatasetError::UnexpectedFormat(format!(
            "pinned sha256 for {} is not a 64-character lowercase hex digest",
            record.path
        )));
    }
    if !(1..=super::hub::MAX_RANGE_BYTES).contains(&policy.chunk_bytes) || policy.max_retries > 10 {
        return Err(DatasetError::InvalidArgument(
            "download range must be 1..=16 MiB and retries at most 10".into(),
        ));
    }

    // Pre-download checks against the Hub metadata: size bound, pinned size, and the
    // LFS oid when the Hub exposes it through the client.
    if record.bytes > policy.max_file_bytes {
        return Err(DatasetError::Oversize {
            path: record.path.clone(),
            bytes: record.bytes,
            max_bytes: policy.max_file_bytes,
        });
    }
    let lock_path = dest.with_file_name(format!(
        "{}.download.lock",
        dest.file_name().unwrap_or_default().to_string_lossy()
    ));
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(super::io_error(&lock_path))?;
    lock.try_lock()
        .map_err(|error| super::io_error(&lock_path)(error.into()))?;
    let part = part_path(dest);
    if dest.try_exists().map_err(super::io_error(dest))? {
        verify_file_with_permit(dest, record, permit)?;
        // A crash between linking and unlinking can leave both names.
        match fs::remove_file(&part) {
            Ok(()) => fsutil::fsync_dir(dest).map_err(super::io_error(dest))?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(super::io_error(&part)(error)),
        }
        progress(DownloadProgress {
            file: record.path.clone(),
            bytes_done: record.bytes,
            bytes_total: record.bytes,
        });
        return Ok(DownloadedFile {
            path: dest.to_path_buf(),
            bytes: record.bytes,
            sha256: record.sha256.clone(),
            resumed_from: record.bytes,
        });
    }
    let info = with_retries(policy, &record.path, permit, |permit| {
        hub.file_info_with_permit(&record.path, permit)
    })?;
    if info.bytes != record.bytes {
        return Err(DatasetError::SizeMismatch {
            path: record.path.clone(),
            expected: record.bytes,
            found: info.bytes,
        });
    }
    if let Some(sha) = info.lfs_sha256
        && !sha.eq_ignore_ascii_case(&record.sha256)
    {
        return Err(DatasetError::ChecksumMismatch {
            path: record.path.clone(),
            expected: record.sha256.clone(),
            computed: sha,
        });
    }
    let open = |path| open_partial(path).map_err(super::io_error(path));
    let mut file = open(&part)?;
    let mut resume_from = file.metadata().map_err(super::io_error(&part))?.len();
    if resume_from > record.bytes {
        drop(file);
        fs::remove_file(&part).map_err(super::io_error(&part))?;
        file = open(&part)?;
        resume_from = 0;
    }
    progress(DownloadProgress {
        file: record.path.clone(),
        bytes_done: resume_from,
        bytes_total: record.bytes,
    });

    let mut hasher = Sha256::new();
    if resume_from > 0 {
        hash_prefix(&mut file, &part, resume_from, &mut hasher, permit)?;
    }

    let mut pos = resume_from;
    while pos < record.bytes {
        let end = pos.saturating_add(policy.chunk_bytes).min(record.bytes);
        let chunk = with_retries(policy, &record.path, permit, |permit| {
            hub.get_range_with_permit(&record.path, pos, end, permit)
        })?;
        if chunk.len() as u64 != end - pos {
            return Err(DatasetError::UnexpectedFormat(format!(
                "range {}..{} of {} returned {} bytes",
                pos,
                end,
                record.path,
                chunk.len()
            )));
        }
        permit()?;
        file.write_all(&chunk).map_err(super::io_error(&part))?;
        hasher.update(&chunk);
        // Bound dirty writes and keep the last completed range across a stop.
        file.sync_data().map_err(super::io_error(&part))?;
        if pos == 0 {
            fsutil::fsync_dir(&part).map_err(super::io_error(&part))?;
        }
        pos = end;
        progress(DownloadProgress {
            file: record.path.clone(),
            bytes_done: pos,
            bytes_total: record.bytes,
        });
    }
    permit()?;
    file.sync_all().map_err(super::io_error(&part))?;
    let len = file.metadata().map_err(super::io_error(&part))?.len();
    if len != record.bytes {
        return Err(DatasetError::SizeMismatch {
            path: record.path.clone(),
            expected: record.bytes,
            found: len,
        });
    }
    drop(file);

    let computed = hex::encode(hasher.finalize());
    if computed != record.sha256 {
        if let Err(error) = fs::remove_file(&part) {
            tracing::warn!(path = %part.display(), %error, "could not discard corrupt partial file");
        }
        return Err(DatasetError::ChecksumMismatch {
            path: record.path.clone(),
            expected: record.sha256.clone(),
            computed,
        });
    }
    permit()?;
    fs::hard_link(&part, dest).map_err(super::io_error(dest))?;
    fs::remove_file(&part).map_err(super::io_error(&part))?;
    fsutil::fsync_dir(dest).map_err(|e| DatasetError::Io {
        path: dest.to_path_buf(),
        source: e,
    })?;
    Ok(DownloadedFile {
        path: dest.to_path_buf(),
        bytes: record.bytes,
        sha256: record.sha256.clone(),
        resumed_from: resume_from,
    })
}

/// Streaming SHA-256 of a file (bounded memory).
pub fn hash_file(path: &Path) -> Result<String, DatasetError> {
    hash_file_with_permit(path, &mut unrestricted)
}

pub(crate) fn hash_file_with_permit(
    path: &Path,
    permit: &mut Permit<'_>,
) -> Result<String, DatasetError> {
    permit()?;
    let file = fsutil::open_regular(path).map_err(super::io_error(path))?;
    let len = file.metadata().map_err(super::io_error(path))?.len();
    hash_open_file(file, path, len, permit)
}

/// Checks that `path` has exactly the size and digest of `record`.
pub fn verify_file(path: &Path, record: &FileRecord) -> Result<(), DatasetError> {
    verify_file_with_permit(path, record, &mut unrestricted)
}

pub(crate) fn verify_file_with_permit(
    path: &Path,
    record: &FileRecord,
    permit: &mut Permit<'_>,
) -> Result<(), DatasetError> {
    permit()?;
    let file = fsutil::open_regular(path).map_err(super::io_error(path))?;
    let len = file.metadata().map_err(super::io_error(path))?.len();
    if len != record.bytes {
        return Err(DatasetError::SizeMismatch {
            path: record.path.clone(),
            expected: record.bytes,
            found: len,
        });
    }
    let computed = hash_open_file(file, path, len, permit)?;
    if computed != record.sha256 {
        return Err(DatasetError::ChecksumMismatch {
            path: record.path.clone(),
            expected: record.sha256.clone(),
            computed,
        });
    }
    Ok(())
}

fn hash_open_file(
    mut file: File,
    path: &Path,
    len: u64,
    permit: &mut Permit<'_>,
) -> Result<String, DatasetError> {
    let mut hasher = Sha256::new();
    hash_prefix(&mut file, path, len, &mut hasher, permit)?;
    Ok(hex::encode(hasher.finalize()))
}

/// Path of the partial download for `dest`.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".part");
    dest.with_file_name(name)
}

fn open_partial(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    let file = {
        use rustix::fs::{Mode, OFlags, open};
        use std::os::unix::fs::MetadataExt;
        let flags = OFlags::RDWR
            | OFlags::APPEND
            | OFlags::CREATE
            | OFlags::NOFOLLOW
            | OFlags::CLOEXEC
            | OFlags::NONBLOCK;
        let file = File::from(open(path, flags, Mode::RUSR | Mode::WUSR)?);
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.nlink() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "partial download is not a private regular file",
            ));
        }
        file
    };
    #[cfg(not(target_os = "linux"))]
    let file = {
        match fs::symlink_metadata(path) {
            Ok(metadata) if !metadata.is_file() => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "partial download is not a regular file",
                ));
            }
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(path)?
    };
    Ok(file)
}

fn hash_prefix(
    file: &mut File,
    path: &Path,
    len: u64,
    hasher: &mut Sha256,
    permit: &mut Permit<'_>,
) -> Result<(), DatasetError> {
    let mut remaining = len;
    let mut buf = vec![0u8; len.min(fsutil::STREAM_BUFFER_BYTES as u64) as usize];
    while remaining > 0 {
        permit()?;
        let want = buf
            .len()
            .min(usize::try_from(remaining).unwrap_or(usize::MAX));
        let n = file.read(&mut buf[..want]).map_err(|e| DatasetError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        if n == 0 {
            return Err(DatasetError::UnexpectedFormat(format!(
                "partial file {} ended before the resume offset {len}",
                path.display()
            )));
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(())
}

/// Runs `f` with bounded retries on retryable hub errors.
fn with_retries<T>(
    policy: &DownloadPolicy,
    file: &str,
    permit: &mut Permit<'_>,
    mut f: impl FnMut(&mut Permit<'_>) -> Result<T, DatasetError>,
) -> Result<T, DatasetError> {
    let mut attempt = 0u32;
    loop {
        permit()?;
        match f(permit) {
            Ok(value) => return Ok(value),
            Err(DatasetError::Hub(e)) if e.is_retryable() && attempt < policy.max_retries => {
                tracing::warn!(file, attempt, error = %e, "retrying hub request");
                let mut remaining = backoff(policy.retry_backoff, attempt);
                while !remaining.is_zero() {
                    permit()?;
                    let slice = remaining.min(super::hub::WORK_POLL);
                    std::thread::sleep(slice);
                    remaining -= slice;
                }
                attempt += 1;
            }
            Err(DatasetError::Hub(e)) if e.is_retryable() => {
                return Err(DatasetError::RetriesExhausted {
                    file: file.to_string(),
                    attempts: attempt + 1,
                    last: e.to_string(),
                });
            }
            Err(error) => return Err(error),
        }
    }
}

/// Exponential backoff: `base * 2^attempt`, capped at [`MAX_RETRY_BACKOFF`].
pub fn backoff(base: Duration, attempt: u32) -> Duration {
    let factor = 1u32 << attempt.min(16);
    base.saturating_mul(factor).min(MAX_RETRY_BACKOFF)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn backoff_doubles_and_caps() {
        let base = Duration::from_millis(100);
        assert_eq!(backoff(base, 0), base);
        assert_eq!(backoff(base, 3), Duration::from_millis(800));
        assert_eq!(backoff(base, 40), MAX_RETRY_BACKOFF);
        assert_eq!(backoff(Duration::ZERO, 5), Duration::ZERO);
    }

    #[test]
    fn part_path_is_adjacent() {
        assert_eq!(
            part_path(Path::new("/a/b.txt")),
            PathBuf::from("/a/b.txt.part")
        );
    }

    #[test]
    fn verify_file_rejects_size_and_digest_mismatches() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        fs::write(&path, b"hello").unwrap();
        let good = FileRecord {
            path: "f.bin".into(),
            bytes: 5,
            sha256: fsutil::sha256_hex(b"hello"),
        };
        assert!(verify_file(&path, &good).is_ok());
        let bad_size = FileRecord {
            bytes: 6,
            ..good.clone()
        };
        assert!(matches!(
            verify_file(&path, &bad_size),
            Err(DatasetError::SizeMismatch { .. })
        ));
        let bad_sha = FileRecord {
            sha256: fsutil::sha256_hex(b"world"),
            ..good.clone()
        };
        assert!(matches!(
            verify_file(&path, &bad_sha),
            Err(DatasetError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn malformed_pinned_digest_is_rejected_before_any_request() {
        let dir = tempfile::tempdir().unwrap();
        let hub = super::super::hub::HfHubFiles::new(
            Some("http://127.0.0.1:9"),
            "o",
            "n",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            dir.path(),
        )
        .unwrap();
        let record = FileRecord {
            path: "f".into(),
            bytes: 1,
            sha256: "nope".into(),
        };
        let result = download_verified(
            &hub,
            &record,
            &dir.path().join("f"),
            &DownloadPolicy::default(),
            &mut |_| {},
        );
        assert!(matches!(result, Err(DatasetError::UnexpectedFormat(_))));
    }

    #[test]
    fn oversized_files_are_rejected_before_any_request() {
        let dir = tempfile::tempdir().unwrap();
        let hub = super::super::hub::HfHubFiles::new(
            Some("http://127.0.0.1:9"),
            "o",
            "n",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            dir.path(),
        )
        .unwrap();
        let record = FileRecord {
            path: "f".into(),
            bytes: 1 << 20,
            sha256: fsutil::sha256_hex(b"x"),
        };
        let policy = DownloadPolicy {
            max_file_bytes: 10,
            ..DownloadPolicy::default()
        };
        let result = download_verified(&hub, &record, &dir.path().join("f"), &policy, &mut |_| {});
        assert!(matches!(result, Err(DatasetError::Oversize { .. })));
    }

    #[test]
    fn io_error_paths_are_reported() {
        let err = DatasetError::Io {
            path: PathBuf::from("/x/y"),
            source: io::Error::other("boom"),
        };
        assert!(err.to_string().contains("/x/y"));
    }
}
