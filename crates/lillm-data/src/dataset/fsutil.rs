//! File publication and the Linux kernel-sealed shard snapshot.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(target_os = "linux")]
use memmap2::Mmap;
use sha2::{Digest, Sha256};

/// 1 MiB streaming buffer used for hashing and copying.
pub(crate) const STREAM_BUFFER_BYTES: usize = 1 << 20;

/// Opens a regular file for reading. Linux rejects symlink endpoints and
/// avoids blocking while checking the type of a maliciously substituted FIFO.
pub(crate) fn open_regular(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    let file = {
        use rustix::fs::{Mode, OFlags, open};
        File::from(open(
            path,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
            Mode::empty(),
        )?)
    };
    #[cfg(not(target_os = "linux"))]
    let file = {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected a regular file",
            ));
        }
        File::open(path)?
    };
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular file",
        ));
    }
    Ok(file)
}

/// Loads a small JSON manifest without a size-dependent allocation on malformed input.
pub(crate) fn read_manifest(path: &Path) -> io::Result<Vec<u8>> {
    const LIMIT: u64 = 4 << 20;
    let mut bytes = Vec::new();
    open_regular(path)?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "manifest exceeds four MiB",
        ));
    }
    Ok(bytes)
}

/// Lowercase hex SHA-256 of an in-memory byte slice.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Lowercase hex SHA-256 of everything a reader yields, in bounded memory.
pub(crate) fn sha256_reader_hex(reader: &mut dyn Read) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_BUFFER_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Parses a 64-character lowercase hex digest.
pub(crate) fn parse_digest32(s: &str) -> Option<[u8; 32]> {
    let bytes: [u8; 32] = hex::decode(s).ok()?.try_into().ok()?;
    // Reject mixed/upper-case spellings so digests compare as plain strings.
    if hex::encode(bytes) != s {
        return None;
    }
    Some(bytes)
}

/// Serde helper: `[u8; 32]` digests travel as lowercase hex strings.
pub(crate) mod digest32_serde {
    use super::parse_digest32;
    use serde::{Deserialize, Deserializer, Serializer};

    /// Serializes as lowercase hex.
    pub fn serialize<S: Serializer>(value: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex::encode(value))
    }

    /// Deserializes from lowercase hex.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(d)?;
        parse_digest32(&s)
            .ok_or_else(|| serde::de::Error::custom("expected 64 lowercase hex characters"))
    }
}

/// Removes a temporary file when dropped unless [`TmpGuard::disarm`] was called.
pub(crate) struct TmpGuard(Option<PathBuf>);

impl TmpGuard {
    /// Marks the temporary file as committed: it will not be removed on drop.
    pub fn disarm(mut self) {
        self.0 = None;
    }

    fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }
}

impl Drop for TmpGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take()
            && let Err(error) = fs::remove_file(&path)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %path.display(), %error, "temporary file cleanup failed");
        }
    }
}

/// Creates new staging files; an existing file or symlink is never opened for writing.
pub(crate) fn create_tmp(path: &Path) -> io::Result<(TmpGuard, File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let stem = path.file_name().unwrap_or_default();
    loop {
        let mut name = stem.to_os_string();
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        name.push(format!(".tmp-{}-{id}", std::process::id()));
        let tmp = path.with_file_name(name);
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => return Ok((TmpGuard(Some(tmp)), file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
}

/// `fsync` + `rename` + directory `fsync`: after this returns the new content of
/// `path` is durable and readers never observe a partially written file.
pub(crate) fn commit_tmp(guard: TmpGuard, path: &Path, file: File) -> io::Result<()> {
    file.sync_all()?;
    drop(file);
    let tmp = guard
        .path()
        .ok_or_else(|| io::Error::other("temporary file already committed"))?
        .to_path_buf();
    fs::rename(&tmp, path)?;
    guard.disarm();
    fsync_dir(path)
}

/// Publishes a completed file without replacing an existing entry.
pub(crate) fn publish_new(guard: TmpGuard, path: &Path, file: File) -> io::Result<()> {
    file.sync_all()?;
    drop(file);
    let tmp = guard
        .path()
        .ok_or_else(|| io::Error::other("missing staging path"))?;
    fs::hard_link(tmp, path)?;
    drop(guard);
    fsync_dir(path)
}

/// Writes `bytes` to `path` atomically.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let (guard, file) = create_tmp(path)?;
    let mut writer = io::BufWriter::new(file);
    writer.write_all(bytes)?;
    let file = writer.into_inner().map_err(|e| e.into_error())?;
    commit_tmp(guard, path, file)
}

/// Flushes directory metadata so a rename survives a crash (POSIX only; a no-op elsewhere).
#[cfg(unix)]
pub(crate) fn fsync_dir(path: &Path) -> io::Result<()> {
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dir_file = File::open(dir)?;
    dir_file.sync_all()
}

#[cfg(not(unix))]
pub(crate) fn fsync_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Reads exactly `buf.len()` bytes at `offset` without touching the shared file cursor.
pub(crate) fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut remaining = buf;
        let mut offset = offset;
        while !remaining.is_empty() {
            match file.seek_read(remaining, offset) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    offset += n as u64;
                    remaining = &mut remaining[n..];
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom};
        let mut file = file;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }
}

/// An anonymous, private snapshot of a bounded shard. Publication paths, their
/// permissions and their naming convention do not establish mapping safety.
#[cfg(target_os = "linux")]
pub(crate) struct SealedFile(File);

#[cfg(target_os = "linux")]
impl SealedFile {
    /// Copies exactly `len` bytes positionally, then irreversibly seals the inode.
    pub(crate) fn snapshot(source: &File, len: u64) -> io::Result<Self> {
        use std::os::fd::AsRawFd;

        use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, fcntl_get_seals, memfd_create};

        const SEALS: SealFlags = SealFlags::WRITE
            .union(SealFlags::GROW)
            .union(SealFlags::SHRINK)
            .union(SealFlags::SEAL);

        let mut staging = File::from(memfd_create(
            c"lillm-token-shard",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?);
        let mut offset = 0;
        let mut buf = vec![0; STREAM_BUFFER_BYTES.min(len as usize)];
        while offset < len {
            let take = buf.len().min((len - offset) as usize);
            read_exact_at(source, offset, &mut buf[..take])?;
            staging.write_all(&buf[..take])?;
            offset += take as u64;
        }
        fcntl_add_seals(&staging, SEALS)?;
        let readonly = File::open(format!("/proc/self/fd/{}", staging.as_raw_fd()))?;
        if !fcntl_get_seals(&readonly)?.contains(SEALS) || readonly.metadata()?.len() != len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid sealed shard snapshot",
            ));
        }
        Ok(Self(readonly))
    }

    /// The stable read-only descriptor, used to validate the header and digest.
    pub(crate) fn file(&self) -> &File {
        &self.0
    }

    /// The only file-backed mapping in the crate.
    ///
    /// # Safety
    ///
    /// The read-only descriptor refers to a private inode with permanent write,
    /// growth and shrink seals. No process can change its bytes or length while
    /// the mapping lives. The shard reader first validates the length, digest
    /// and token offset on this descriptor. Its optional native `u16` view uses
    /// a checked cast and only exists on little-endian hosts.
    #[allow(unsafe_code)]
    pub(crate) fn map(&self) -> io::Result<Mmap> {
        // SAFETY: the kernel enforces the inode seals for the lifetime of the mapping.
        unsafe { Mmap::map(&self.0) }
    }
}
