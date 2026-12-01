//! LTS1 uses a 112-byte header, 40-byte `(end, sha256)` document records,
//! and a contiguous stream of little-endian u16 token IDs. Digests cover the
//! table and tokens together, each document, and the complete published file.

use std::{
    borrow::Cow,
    fs::File,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use super::{
    FileRecord, MAX_SHARD_BYTES, ShardError, ShardRecord, SpecialToken, Split, TokenCount, fsutil,
    io_error,
};

const HEADER: usize = 112;
const ENTRY: usize = 40;
const MAGIC: &[u8; 4] = b"LTS1";
const VERSION: u16 = 1;

pub(super) fn encoded_len(documents: u64, tokens: u64) -> Option<u64> {
    token_offset(documents)?.checked_add(tokens.checked_mul(2)?)
}

fn token_offset(documents: u64) -> Option<u64> {
    (HEADER as u64).checked_add(documents.checked_mul(ENTRY as u64)?)
}

#[derive(Clone, Copy)]
struct Entry {
    end: usize,
    hash: [u8; 32],
}

#[derive(Default)]
pub(super) struct PendingShard {
    tokens: Vec<u16>,
    entries: Vec<Entry>,
}

impl PendingShard {
    pub(super) fn clear(&mut self) {
        self.tokens.clear();
        self.entries.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn fits(&self, tokens: TokenCount, max_bytes: usize) -> bool {
        TokenCount::new(self.tokens.len() as u64)
            .checked_add(tokens)
            .ok()
            .and_then(|count| encoded_len(self.entries.len() as u64 + 1, count.get()))
            .is_some_and(|len| len <= max_bytes as u64)
    }

    pub(super) fn push(&mut self, ids: &[u16]) -> Result<(), ShardError> {
        if ids.is_empty() || ids.iter().any(|&id| SpecialToken::from_id(id).is_some()) {
            return Err(ShardError::Invalid(
                "literal story encoded to no tokens or contained a control".into(),
            ));
        }
        let start = self.tokens.len();
        self.tokens.push(SpecialToken::Bos.id());
        self.tokens.extend_from_slice(ids);
        self.tokens.push(SpecialToken::Eos.id());
        let end = self.tokens.len();
        let mut h = Sha256::new();
        visit_token_bytes(&self.tokens[start..end], |bytes| {
            h.update(bytes);
            Ok(())
        })?;
        self.entries.push(Entry {
            end,
            hash: h.finalize().into(),
        });
        Ok(())
    }

    pub(super) fn publish(
        &self,
        root: &Path,
        split: Split,
        vocab_size: usize,
        tokenizer: [u8; 32],
    ) -> Result<ShardRecord, ShardError> {
        let documents = self.entries.len() as u64;
        let tokens = self.tokens.len() as u64;
        let total = encoded_len(documents, tokens)
            .ok_or_else(|| ShardError::Invalid("shard size overflow".into()))?;
        let data_offset = token_offset(documents)
            .ok_or_else(|| ShardError::Invalid("shard offset overflow".into()))?;
        let mut table = Vec::with_capacity(self.entries.len() * ENTRY);
        for entry in &self.entries {
            table.extend_from_slice(&(entry.end as u64).to_le_bytes());
            table.extend_from_slice(&entry.hash);
        }
        let mut h = Sha256::new();
        h.update(&table);
        visit_token_bytes(&self.tokens, |bytes| {
            h.update(bytes);
            Ok(())
        })?;
        let mut header = [0; HEADER];
        header[..4].copy_from_slice(MAGIC);
        header[4..6].copy_from_slice(&VERSION.to_le_bytes());
        header[6] = split.code();
        header[8..12].copy_from_slice(&(vocab_size as u32).to_le_bytes());
        header[16..24].copy_from_slice(&documents.to_le_bytes());
        header[24..32].copy_from_slice(&tokens.to_le_bytes());
        header[32..40].copy_from_slice(&data_offset.to_le_bytes());
        header[40..72].copy_from_slice(&tokenizer);
        header[72..104].copy_from_slice(&h.finalize());

        let tmp = root.join("stage.lts");
        let (guard, file) = fsutil::create_tmp(&tmp).map_err(io_error(&tmp))?;
        let mut writer = BufWriter::with_capacity(64 << 10, file);
        let mut h = Sha256::new();
        for bytes in [&header[..], &table] {
            writer.write_all(bytes).map_err(io_error(&tmp))?;
            h.update(bytes);
        }
        visit_token_bytes(&self.tokens, |bytes| {
            writer.write_all(bytes).map_err(io_error(&tmp))?;
            h.update(bytes);
            Ok(())
        })?;
        let hash = hex::encode(h.finalize());
        let name = format!("{hash}.lts");
        let path = root.join(&name);
        let file = writer
            .into_inner()
            .map_err(|e| io_error(&tmp)(e.into_error()))?;
        let record = ShardRecord {
            file: FileRecord {
                path: name,
                bytes: total,
                sha256: hash,
            },
            documents,
            tokens: TokenCount::new(tokens),
        };
        match fsutil::publish_new(guard, &path, file) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                // A restart may find a previously published file but no manifest.
                // Verify it; never rewrite or truncate the inode.
                ShardReader::open_buffered(&path, &record, split, vocab_size, tokenizer)?;
            }
            Err(e) => return Err(io_error(&path)(e)),
        }
        Ok(record)
    }
}

fn visit_token_bytes(
    ids: &[u16],
    mut visit: impl FnMut(&[u8]) -> Result<(), ShardError>,
) -> Result<(), ShardError> {
    #[cfg(target_endian = "little")]
    return visit(bytemuck::cast_slice(ids));
    #[cfg(target_endian = "big")]
    {
        let mut buffer = [0; 8192];
        for chunk in ids.chunks(buffer.len() / 2) {
            for (output, id) in buffer.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                output.copy_from_slice(&id.to_le_bytes());
            }
            visit(&buffer[..chunk.len() * 2])?;
        }
        Ok(())
    }
}

/// How the reader accesses token bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    /// A Linux read-only mapping of a private inode with permanent write and size seals.
    SealedMmap,
    /// Bounded positional reads when immutability or native token alignment cannot
    /// be guaranteed. Every accessed document is checked against its original digest.
    Buffered,
}

enum Backing {
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    Mapping(memmap2::Mmap),
    Buffered(File),
}

/// One pinned shard. A native mapped document can be borrowed without allocating.
pub struct ShardReader {
    backing: Backing,
    entries: Vec<Entry>,
    data_offset: usize,
    path: PathBuf,
}

impl ShardReader {
    /// Validates a file against its manifest. Anonymous sealing is attempted only
    /// on supported hosts; arbitrary filesystem paths are never directly mapped.
    pub fn open(
        path: &Path,
        record: &ShardRecord,
        split: Split,
        vocab_size: usize,
        tokenizer: [u8; 32],
    ) -> Result<Self, ShardError> {
        let source = fsutil::open_regular(path).map_err(io_error(path))?;
        check_len(path, &source, record)?;
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        match fsutil::SealedFile::snapshot(&source, record.file.bytes) {
            Ok(sealed) => {
                let (entries, data_offset) =
                    validate(path, sealed.file(), record, split, vocab_size, tokenizer)?;
                match sealed.map() {
                    Ok(map) => {
                        return Ok(Self {
                            backing: Backing::Mapping(map),
                            entries,
                            data_offset,
                            path: path.into(),
                        });
                    }
                    Err(error) => {
                        tracing::debug!(path = %path.display(), %error, "using buffered shard reads")
                    }
                }
            }
            Err(error) => {
                tracing::debug!(path = %path.display(), %error, "using buffered shard reads")
            }
        }
        Self::from_buffered(path, source, record, split, vocab_size, tokenizer)
    }

    /// Forces the explicitly verified buffered path, independent of platform.
    pub fn open_buffered(
        path: &Path,
        record: &ShardRecord,
        split: Split,
        vocab_size: usize,
        tokenizer: [u8; 32],
    ) -> Result<Self, ShardError> {
        let source = fsutil::open_regular(path).map_err(io_error(path))?;
        check_len(path, &source, record)?;
        Self::from_buffered(path, source, record, split, vocab_size, tokenizer)
    }

    fn from_buffered(
        path: &Path,
        source: File,
        record: &ShardRecord,
        split: Split,
        vocab_size: usize,
        tokenizer: [u8; 32],
    ) -> Result<Self, ShardError> {
        let (entries, data_offset) = validate(path, &source, record, split, vocab_size, tokenizer)?;
        Ok(Self {
            backing: Backing::Buffered(source),
            entries,
            data_offset,
            path: path.into(),
        })
    }

    /// The actual access strategy; callers can report fallback explicitly.
    pub fn mode(&self) -> AccessMode {
        match self.backing {
            #[cfg(all(target_os = "linux", target_endian = "little"))]
            Backing::Mapping(_) => AccessMode::SealedMmap,
            Backing::Buffered(_) => AccessMode::Buffered,
        }
    }

    /// Number of documents in the shard.
    pub fn document_count(&self) -> usize {
        self.entries.len()
    }

    /// Stored token count of a document, including BOS and EOS.
    pub fn document_len(&self, document: usize) -> Option<usize> {
        self.entries
            .get(document)
            .map(|entry| entry.end - self.start(document))
    }

    fn start(&self, document: usize) -> usize {
        document
            .checked_sub(1)
            .map_or(0, |previous| self.entries[previous].end)
    }

    /// Gets a complete validated document including BOS and EOS.
    pub fn document(&self, document: usize) -> Result<Cow<'_, [u16]>, ShardError> {
        let invalid = || {
            ShardError::Invalid(format!(
                "{}: invalid document {document}",
                self.path.display()
            ))
        };
        let entry = self.entries.get(document).ok_or_else(invalid)?;
        let start = self.data_offset + self.start(document) * 2;
        let end = self.data_offset + entry.end * 2;
        match &self.backing {
            #[cfg(all(target_os = "linux", target_endian = "little"))]
            Backing::Mapping(map) => {
                let bytes = map.get(start..end).ok_or_else(invalid)?;
                Ok(Cow::Borrowed(
                    bytemuck::try_cast_slice(bytes).map_err(|_| invalid())?,
                ))
            }
            Backing::Buffered(source) => {
                read_token_document(source, start, end, entry.hash, &self.path).map(Cow::Owned)
            }
        }
    }
}

/// Validated document table without retaining a mapping or file descriptor.
/// Random document order needs this to avoid verifying a whole shard at every
/// switch. Subsequent reads verify the individual pinned document digest.
pub(crate) struct ShardIndex {
    entries: Vec<Entry>,
    data_offset: usize,
    path: PathBuf,
}

impl ShardIndex {
    pub(super) fn open(
        path: &Path,
        record: &ShardRecord,
        split: Split,
        vocab_size: usize,
        tokenizer: [u8; 32],
    ) -> Result<Self, ShardError> {
        let file = fsutil::open_regular(path).map_err(io_error(path))?;
        check_len(path, &file, record)?;
        let (entries, data_offset) = validate(path, &file, record, split, vocab_size, tokenizer)?;
        Ok(Self {
            entries,
            data_offset,
            path: path.into(),
        })
    }

    pub(crate) fn document_lengths(&self) -> impl Iterator<Item = usize> + '_ {
        let mut previous = 0;
        self.entries.iter().map(move |entry| {
            let len = entry.end - previous;
            previous = entry.end;
            len
        })
    }

    pub(crate) fn document_len(&self, document: usize) -> usize {
        let previous = document.checked_sub(1).map_or(0, |i| self.entries[i].end);
        self.entries[document].end - previous
    }

    pub(crate) fn open_file(&self) -> Result<File, ShardError> {
        fsutil::open_regular(&self.path).map_err(io_error(&self.path))
    }

    pub(crate) fn document(&self, file: &File, document: usize) -> Result<Vec<u16>, ShardError> {
        let end = self.entries[document];
        let start = document.checked_sub(1).map_or(0, |i| self.entries[i].end);
        read_token_document(
            file,
            self.data_offset + start * 2,
            self.data_offset + end.end * 2,
            end.hash,
            &self.path,
        )
    }
}

fn read_token_document(
    file: &File,
    start: usize,
    end: usize,
    digest: [u8; 32],
    path: &Path,
) -> Result<Vec<u16>, ShardError> {
    // Read into the output allocation, then byte-swap in place when needed.
    let mut ids = vec![0u16; (end - start) / 2];
    let bytes = bytemuck::cast_slice_mut(&mut ids);
    fsutil::read_exact_at(file, start as u64, bytes).map_err(io_error(path))?;
    if <[u8; 32]>::from(Sha256::digest(bytes)) != digest {
        return Err(ShardError::Invalid(format!(
            "{}: invalid document digest",
            path.display()
        )));
    }
    #[cfg(target_endian = "big")]
    for id in &mut ids {
        *id = u16::from_le(*id);
    }
    Ok(ids)
}

fn check_len(path: &Path, file: &File, record: &ShardRecord) -> Result<(), ShardError> {
    let length = file.metadata().map_err(io_error(path))?.len();
    if !(HEADER as u64..=MAX_SHARD_BYTES as u64).contains(&length) || length != record.file.bytes {
        return Err(ShardError::Invalid(format!(
            "{}: unexpected shard length {length}",
            path.display()
        )));
    }
    Ok(())
}

fn validate(
    path: &Path,
    file: &File,
    record: &ShardRecord,
    split: Split,
    vocab_size: usize,
    tokenizer: [u8; 32],
) -> Result<(Vec<Entry>, usize), ShardError> {
    let invalid = |field: &str| ShardError::Invalid(format!("{}: invalid {field}", path.display()));
    let mut header = [0; HEADER];
    fsutil::read_exact_at(file, 0, &mut header).map_err(io_error(path))?;
    if &header[..4] != MAGIC
        || header[4..6] != VERSION.to_le_bytes()
        || header[6] != split.code()
        || header[7] != 0
        || header[12..16] != [0; 4]
        || header[40..72] != tokenizer
        || header[104..112] != [0; 8]
    {
        return Err(invalid("LTS1 header, split, or tokenizer"));
    }
    if !(super::MIN_VOCAB_SIZE..=super::MAX_VOCAB_SIZE).contains(&vocab_size)
        || header[8..12] != (vocab_size as u32).to_le_bytes()
    {
        return Err(invalid("vocabulary size"));
    }
    let read = |bytes: &[u8]| {
        bytes
            .try_into()
            .map(u64::from_le_bytes)
            .map_err(|_| invalid("integer field"))
    };
    let documents = read(&header[16..24])?;
    let tokens = read(&header[24..32])?;
    let data_offset = read(&header[32..40])?;
    if documents == 0
        || documents != record.documents
        || tokens != record.tokens.get()
        || token_offset(documents) != Some(data_offset)
        || !data_offset.is_multiple_of(2)
        || encoded_len(documents, tokens) != Some(record.file.bytes)
        || tokens / 3 < documents
    {
        return Err(invalid("token offset, alignment, or counts"));
    }
    // The total size was bounded before reading; all table offsets fit usize.
    let mut table = vec![0; data_offset as usize - HEADER];
    fsutil::read_exact_at(file, HEADER as u64, &mut table).map_err(io_error(path))?;
    let mut entries = Vec::with_capacity(documents as usize);
    let mut previous = 0;
    for chunk in table.as_chunks::<ENTRY>().0 {
        let end = read(&chunk[..8])?;
        if end > tokens || end < previous + 3 {
            return Err(invalid("document boundaries"));
        }
        entries.push(Entry {
            end: end as usize,
            hash: chunk[8..]
                .try_into()
                .map_err(|_| invalid("document digest"))?,
        });
        previous = end;
    }
    if previous != tokens {
        return Err(invalid("last document boundary"));
    }
    let mut payload = Sha256::new();
    payload.update(&table);
    let mut whole = Sha256::new();
    whole.update(header);
    whole.update(&table);
    drop(table);
    let mut offset = data_offset;
    let mut bytes = vec![0; fsutil::STREAM_BUFFER_BYTES.min((record.file.bytes - offset) as usize)];
    let mut document_hash = Sha256::new();
    let mut pending = entries.iter();
    let mut next = pending.next();
    let mut document_start = data_offset as usize;
    while offset < record.file.bytes {
        let take = bytes.len().min((record.file.bytes - offset) as usize);
        fsutil::read_exact_at(file, offset, &mut bytes[..take]).map_err(io_error(path))?;
        payload.update(&bytes[..take]);
        whole.update(&bytes[..take]);
        let mut start = offset as usize;
        let chunk_end = start + take;
        let chunk_start = start;
        while start < chunk_end {
            let entry = next.ok_or_else(|| invalid("document boundary"))?;
            let document_end = data_offset as usize + entry.end * 2;
            let end = document_end.min(chunk_end);
            let content = &bytes[start - chunk_start..end - chunk_start];
            document_hash.update(content);
            let mut ids = content.as_chunks::<2>().0.iter().copied();
            let read_id = u16::from_le_bytes;
            if start == document_start && ids.next().map(read_id) != Some(SpecialToken::Bos.id()) {
                return Err(invalid("document BOS"));
            }
            if end == document_end {
                if ids.next_back().map(read_id) != Some(SpecialToken::Eos.id())
                    || <[u8; 32]>::from(document_hash.finalize_reset()) != entry.hash
                {
                    return Err(invalid("document EOS or digest"));
                }
                next = pending.next();
                document_start = end;
            }
            if ids
                .map(read_id)
                .any(|id| usize::from(id) >= vocab_size || SpecialToken::from_id(id).is_some())
            {
                return Err(invalid("document token id"));
            }
            start = end;
        }
        offset += take as u64;
    }
    if payload.finalize()[..] != header[72..104]
        || fsutil::parse_digest32(&record.file.sha256) != Some(whole.finalize().into())
    {
        return Err(invalid("payload or file digest"));
    }
    Ok((entries, data_offset as usize))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn immutable_snapshot_survives_disk_overwrite_and_buffered_detects_it() {
        let dir = tempfile::tempdir().unwrap();
        let mut pending = PendingShard::default();
        pending.push(&[0, 1, 255]).unwrap();
        let tokenizer = [1; 32];
        let record = pending
            .publish(dir.path(), Split::Train, 263, tokenizer)
            .unwrap();
        let path = dir.path().join(&record.file.path);
        let mapped = ShardReader::open(&path, &record, Split::Train, 263, tokenizer).unwrap();
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        assert_eq!(
            mapped.mode(),
            AccessMode::SealedMmap,
            "exercise kernel sealing and mmap on Linux"
        );
        let buffered =
            ShardReader::open_buffered(&path, &record, Split::Train, 263, tokenizer).unwrap();
        let ids = [SpecialToken::Bos.id(), 0, 1, 255, SpecialToken::Eos.id()];
        assert_eq!(
            &*mapped.document(0).unwrap(),
            &ids,
            "native document round trip"
        );
        assert_eq!(
            &*buffered.document(0).unwrap(),
            &ids,
            "positional document round trip"
        );
        assert!(
            mapped.document(1).is_err(),
            "one-past-end access must be checked"
        );
        std::fs::write(&path, []).unwrap();
        assert!(
            buffered.document(0).is_err(),
            "positional reads fail on truncation"
        );
        if mapped.mode() == AccessMode::SealedMmap {
            assert_eq!(
                &*mapped.document(0).unwrap(),
                &ids,
                "original disk inode is not mapped"
            );
        }
        assert!(
            ShardReader::open(&path, &record, Split::Train, 263, tokenizer).is_err(),
            "truncated shard must fail before mapping"
        );
    }

    #[test]
    fn rejects_misalignment_and_preserves_a_conflicting_published_inode() {
        let dir = tempfile::tempdir().unwrap();
        let mut pending = PendingShard::default();
        pending.push(&[10]).unwrap();
        let tokenizer = [1; 32];
        let record = pending
            .publish(dir.path(), Split::Train, 263, tokenizer)
            .unwrap();
        let path = dir.path().join(&record.file.path);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[32] |= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            ShardReader::open(&path, &record, Split::Train, 263, tokenizer).is_err(),
            "misaligned token offsets must fail before mapping"
        );
        assert!(
            pending
                .publish(dir.path(), Split::Train, 263, tokenizer)
                .is_err(),
            "a conflicting inode must not be replaced"
        );
        assert_eq!(
            std::fs::read(path).unwrap(),
            bytes,
            "failed publication leaves the existing inode untouched"
        );
    }
}
