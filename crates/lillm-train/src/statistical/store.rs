//! Versioned, checksummed persistence of fitted counts.
//!
//! A published model is the directory `root/<manifest sha256>/` holding
//! `manifest.json` and `counts.lnc`, laid out like a native checkpoint: the
//! files are written into a private temporary directory inside `root`,
//! fsynced, and the complete directory is published by one atomic no-replace
//! rename followed by a parent sync. Loading re-verifies the directory name,
//! the manifest digest, the format, the counts length and digest and the
//! internal consistency of every stored total; any disagreement refuses the
//! artefact instead of repairing it.

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use lillm_data::dataset::Split;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::table::{FORMAT_VERSION, Table};
use super::{FitFacts, NgramCounts, Sha256Digest, StatisticalError};
use crate::checkpoint::FileFingerprint;

/// Manifest format discriminator.
pub const COUNTS_FORMAT: &str = "lillm.statistical-counts.v1";
const MANIFEST_FILE: &str = "manifest.json";
const COUNTS_FILE: &str = "counts.lnc";
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_COUNTS_BYTES: u64 = 1 << 30;

/// Manifest for one complete fitted statistical model.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CountsManifest {
    /// Manifest format discriminator.
    pub format: String,
    /// Count file schema version.
    pub format_version: u32,
    /// Fit facts: identity, exposure, order, smoothing, vocabulary and stop.
    pub facts: FitFacts,
    /// Exact length and SHA-256 of the counts payload.
    pub counts: FileFingerprint,
}

/// A fitted model that reached the atomic publish boundary.
#[derive(Clone, Debug)]
pub struct PublishedCounts {
    /// Final directory, not the staging path.
    pub path: PathBuf,
    /// SHA-256 of the exact durable manifest bytes, also the directory name.
    pub digest: Sha256Digest,
    /// Verified versioned manifest.
    pub manifest: CountsManifest,
    /// Combined length of the manifest and counts payloads.
    pub bytes: u64,
}

/// Complete, synced counts that are still private until their final rename.
pub struct PendingCounts {
    dir: tempfile::TempDir,
    published: PublishedCounts,
}

impl PendingCounts {
    /// Final identity and manifest, for preparing a fenced registry write.
    #[must_use]
    pub fn publication(&self) -> &PublishedCounts {
        &self.published
    }

    /// Commit by an atomic no-replace rename and parent-directory sync.
    /// Call inside the registry's live-claim publication fence; every write
    /// and hash happened in [`NgramCounts::stage`], before the fence.
    pub fn publish(self) -> Result<PublishedCounts, StatisticalError> {
        let Self { dir, published } = self;
        at(
            &published.path,
            rename_no_replace(dir.path(), &published.path),
        )?;
        let root = published
            .path
            .parent()
            .ok_or(StatisticalError::Invalid("counts directory has no parent"))?;
        at(root, sync_dir(root))?;
        Ok(published)
    }
}

impl NgramCounts {
    /// Write, hash and fsync this model into a private staging directory
    /// under `root`, an existing worker-owned directory, without publishing.
    #[tracing::instrument(level = "debug", skip_all, fields(model_id = %self.facts.model_id), err)]
    pub fn stage(&self, root: &Path) -> Result<PendingCounts, StatisticalError> {
        let dir = at(
            root,
            tempfile::Builder::new()
                .prefix(".pending-")
                .tempdir_in(root),
        )?;
        let staging = dir.path();
        let counts_path = staging.join(COUNTS_FILE);
        let mut writer = HashingWriter::new(BufWriter::new(at(
            &counts_path,
            File::create(&counts_path),
        )?));
        at(
            &counts_path,
            self.table
                .write_to(self.order, self.vocab_size, &mut writer),
        )?;
        let counts = at(&counts_path, writer.finish())?;
        let manifest = CountsManifest {
            format: COUNTS_FORMAT.into(),
            format_version: FORMAT_VERSION,
            facts: self.facts.clone(),
            counts,
        };
        let (digest, manifest_bytes) = write_json(&staging.join(MANIFEST_FILE), &manifest)?;
        let bytes = manifest_bytes
            .checked_add(counts.bytes)
            .ok_or(StatisticalError::Overflow("artefact bytes"))?;
        at(staging, sync_dir(staging))?;
        Ok(PendingCounts {
            dir,
            published: PublishedCounts {
                path: root.join(digest.to_string()),
                digest,
                manifest,
                bytes,
            },
        })
    }

    /// Stage and publish in one step. Callers that hold a registry fence use
    /// [`Self::stage`] and [`PendingCounts::publish`] instead. A published
    /// model is never overwritten in place.
    pub fn publish(&self, root: &Path) -> Result<PublishedCounts, StatisticalError> {
        self.stage(root)?.publish()
    }

    /// Verify and load a published model. Refuses a directory whose name is
    /// not the manifest digest, a foreign or newer format, a counts payload
    /// whose length or digest disagrees with the manifest, inconsistent facts
    /// or counts that do not sum to the recorded exposure.
    #[tracing::instrument(level = "debug", skip_all, fields(path = %path.display()), err)]
    pub fn load(path: &Path) -> Result<Self, StatisticalError> {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or(StatisticalError::Invalid("counts directory name"))?;
        let expected: Sha256Digest = name.parse().map_err(|_| {
            StatisticalError::Invalid("counts directory is not a published manifest digest")
        })?;
        let (bytes, digest) = read_bounded(&path.join(MANIFEST_FILE), MAX_MANIFEST_BYTES)?;
        if expected != digest {
            return Err(StatisticalError::Invalid("manifest checksum mismatch"));
        }
        let manifest: CountsManifest = serde_json::from_slice(&bytes)?;
        let facts = &manifest.facts;
        if manifest.format != COUNTS_FORMAT
            || manifest.format_version != FORMAT_VERSION
            || facts.software_version != env!("CARGO_PKG_VERSION")
        {
            return Err(StatisticalError::Invalid(
                "manifest format, version or software",
            ));
        }
        validate_facts(facts)?;
        let counts_path = path.join(COUNTS_FILE);
        let (file, bytes) = open_bounded(&counts_path, MAX_COUNTS_BYTES)?;
        if bytes != manifest.counts.bytes {
            return Err(StatisticalError::Invalid("counts length mismatch"));
        }
        let mut reader = HashingReader {
            inner: BufReader::new(file),
            digest: Sha256::new(),
        };
        let table = Table::read_from(&mut reader, bytes, facts.order, facts.vocab_size)?;
        if at(&counts_path, reader.read(&mut [0]))? != 0
            || Sha256Digest::from(<[u8; 32]>::from(reader.digest.finalize()))
                != manifest.counts.sha256
        {
            return Err(StatisticalError::Invalid(
                "counts checksum or trailing bytes",
            ));
        }
        let total = table
            .total_events()
            .ok_or(StatisticalError::Overflow("context total"))?;
        if u64::try_from(table.entries()).ok() != Some(facts.entries)
            || u64::try_from(table.contexts()).ok() != Some(facts.contexts)
            || total != facts.valid_targets.get()
        {
            return Err(StatisticalError::Invalid(
                "counts disagree with the recorded entries, contexts or exposure",
            ));
        }
        Ok(Self {
            order: facts.order,
            alpha: facts.alpha,
            vocab_size: facts.vocab_size,
            table,
            facts: facts.clone(),
        })
    }
}

/// Cross-check persisted facts that do not depend on the counts payload.
fn validate_facts(facts: &FitFacts) -> Result<(), StatisticalError> {
    let mass = facts.alpha * f64::from(facts.vocab_size);
    if NonZeroU32::new(facts.vocab_size).is_none()
        || facts.vocab_size > u32::from(u16::MAX)
        || !facts.alpha.is_finite()
        || facts.alpha <= 0.0
        || !mass.is_finite()
        || mass <= 0.0
    {
        return Err(StatisticalError::Invalid(
            "recorded smoothing or vocabulary",
        ));
    }
    if facts.split != Split::Train {
        return Err(StatisticalError::Invalid(
            "recorded fit split is not the training split",
        ));
    }
    let targets = facts.valid_targets.get();
    if targets == 0
        || facts.batches == 0
        || facts.contexts == 0
        || facts.entries < facts.contexts
        || facts.entries > targets
        || facts.exposure.as_ref().is_some_and(|exposure| {
            exposure.split != Split::Train || exposure.valid_targets.get() < targets
        })
    {
        return Err(StatisticalError::Invalid(
            "recorded fit facts are inconsistent",
        ));
    }
    Ok(())
}

/// Read a regular file of at most `max` bytes and hash exactly those bytes.
fn read_bounded(path: &Path, max: u64) -> Result<(Vec<u8>, Sha256Digest), StatisticalError> {
    let (file, len) = open_bounded(path, max)?;
    let mut bytes = Vec::new();
    at(path, file.take(max + 1).read_to_end(&mut bytes))?;
    if bytes.len() as u64 != len {
        return Err(StatisticalError::Invalid("artefact changed while reading"));
    }
    let digest = Sha256Digest::of(&bytes);
    Ok((bytes, digest))
}

fn open_bounded(path: &Path, max: u64) -> Result<(File, u64), StatisticalError> {
    #[cfg(unix)]
    let file = {
        use rustix::fs::{Mode, OFlags, open};
        File::from(at(
            path,
            open(
                path,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(io::Error::from),
        )?)
    };
    #[cfg(not(unix))]
    let file = {
        if !at(path, std::fs::symlink_metadata(path))?.is_file() {
            return Err(StatisticalError::Invalid("artefact is not a regular file"));
        }
        at(path, File::open(path))?
    };
    let meta = at(path, file.metadata())?;
    if !meta.is_file() || meta.len() > max {
        return Err(StatisticalError::Invalid(
            "artefact file is not a regular file within its size cap",
        ));
    }
    Ok((file, meta.len()))
}

struct HashingReader {
    inner: BufReader<File>,
    digest: Sha256,
}

impl Read for HashingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read = self.inner.read(buf)?;
        self.digest.update(&buf[..read]);
        Ok(read)
    }
}

/// Create, write, fsync and fingerprint one JSON document.
fn write_json<T: Serialize>(
    path: &Path,
    value: &T,
) -> Result<(Sha256Digest, u64), StatisticalError> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(StatisticalError::Invalid(
            "counts manifest exceeds its size cap",
        ));
    }
    let mut file = at(
        path,
        OpenOptions::new().write(true).create_new(true).open(path),
    )?;
    at(path, file.write_all(&bytes))?;
    at(path, file.sync_all())?;
    Ok((
        Sha256Digest::of(&bytes),
        u64::try_from(bytes.len()).map_err(|_| StatisticalError::Overflow("manifest bytes"))?,
    ))
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

#[cfg(target_os = "linux")]
fn rename_no_replace(from: &Path, to: &Path) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE).map_err(io::Error::from)
}

#[cfg(not(target_os = "linux"))]
fn rename_no_replace(from: &Path, to: &Path) -> io::Result<()> {
    if to.symlink_metadata().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "counts destination already exists",
        ));
    }
    std::fs::rename(from, to)
}

fn at<T>(path: &Path, result: io::Result<T>) -> Result<T, StatisticalError> {
    result.map_err(|source| StatisticalError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Buffered writer that hashes and counts exactly the bytes it hands to the file.
struct HashingWriter {
    inner: BufWriter<File>,
    hasher: Sha256,
    bytes: u64,
}

impl HashingWriter {
    fn new(inner: BufWriter<File>) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    /// Flush, fsync and return the payload fingerprint.
    fn finish(mut self) -> io::Result<FileFingerprint> {
        self.inner.flush()?;
        let file = self
            .inner
            .into_inner()
            .map_err(|error| error.into_error())?;
        file.sync_all()?;
        Ok(FileFingerprint {
            bytes: self.bytes,
            sha256: Sha256Digest::from(<[u8; 32]>::from(self.hasher.finalize())),
        })
    }
}

impl Write for HashingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
