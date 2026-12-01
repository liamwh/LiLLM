//! Streaming raw-document readers for the two supported raw formats.
//!
//! Both readers walk the raw file line by line with bounded buffers: nothing
//! larger than one document is ever held in memory.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::{DatasetError, download::Permit, fsutil};

/// Separator line between TinyStories documents.
pub const ENDOFTEXT_SEPARATOR: &str = "<|endoftext|>";

/// Upper bound on a single line (and therefore on a buffered document): 8 MiB.
pub const MAX_DOCUMENT_BYTES: usize = 8 << 20;

/// Format of an immutable raw file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum RawFormat {
    /// One JSON object per line with at least `id` and `text`.
    Jsonl = 1,
    /// Plain UTF-8 text with documents separated by `<|endoftext|>` lines.
    EndoftextDelimited = 2,
}

impl RawFormat {
    /// Stable format code stored in the index header.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// Parses a format code.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Jsonl),
            2 => Some(Self::EndoftextDelimited),
            _ => None,
        }
    }
}

/// The JSON line schema of the fixture corpus.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FixtureLine {
    /// Stable document id.
    pub id: String,
    /// Story text.
    pub text: String,
    /// Optional title.
    #[serde(default)]
    pub title: Option<String>,
    /// Optional character names.
    #[serde(default)]
    pub characters: Option<Vec<String>>,
    /// Optional setting.
    #[serde(default)]
    pub setting: Option<String>,
}

/// Content of one raw document slot.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RawContent {
    /// Text between separators, already trimmed.
    Text(String),
    /// A parsed JSONL line.
    Json(FixtureLine),
    /// Unusable content.
    Malformed {
        /// `true` when the bytes were not valid UTF-8, `false` for unparseable JSON.
        utf8: bool,
    },
}

/// One document slot of a raw file.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RawDocument {
    /// 0-based position of the slot in the raw file (counting every slot).
    pub ordinal: u64,
    /// Byte offset of the document range in the raw file.
    pub start: u64,
    /// Byte length of the document range (0 for an empty slot).
    pub len: u32,
    /// Parsed content.
    pub content: RawContent,
    /// True if the slot ended at an explicit TinyStories record separator.
    pub terminated: bool,
}

/// Line reader that tracks byte offsets and bounds line length.
struct LineReader {
    inner: BufReader<File>,
    pos: u64,
}

impl LineReader {
    fn new(file: File) -> Self {
        Self {
            inner: BufReader::with_capacity(1 << 16, file),
            pos: 0,
        }
    }

    /// Reads the next line (including its `\n`) into `buf`. Returns the line's
    /// byte offset, or `None` at end of file. Fails when a line exceeds
    /// [`MAX_DOCUMENT_BYTES`].
    fn next_line(&mut self, buf: &mut Vec<u8>) -> io::Result<Option<u64>> {
        buf.clear();
        let start = self.pos;
        let mut limited = (&mut self.inner).take(MAX_DOCUMENT_BYTES as u64 + 1);
        let n = limited.read_until(b'\n', buf)?;
        self.pos += n as u64;
        if n == 0 {
            return Ok(None);
        }
        if n > MAX_DOCUMENT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line exceeds {MAX_DOCUMENT_BYTES} bytes"),
            ));
        }
        Ok(Some(start))
    }
}

fn io_error(path: &Path, e: io::Error) -> DatasetError {
    if e.kind() == io::ErrorKind::InvalidData {
        return DatasetError::UnexpectedFormat(format!("{}: {e}", path.display()));
    }
    DatasetError::Io {
        path: path.to_path_buf(),
        source: e,
    }
}

/// Removes one trailing line terminator (`\n` or `\r\n`).
pub(crate) fn strip_newline(line: &[u8]) -> &[u8] {
    let mut end = line.len();
    if end > 0 && line[end - 1] == b'\n' {
        end -= 1;
    }
    if end > 0 && line[end - 1] == b'\r' {
        end -= 1;
    }
    &line[..end]
}

fn is_blank(line: &[u8]) -> bool {
    line.iter().all(|b| b.is_ascii_whitespace())
}

fn is_separator(line_with_newline: &[u8]) -> bool {
    std::str::from_utf8(strip_newline(line_with_newline))
        .is_ok_and(|t| t.trim() == ENDOFTEXT_SEPARATOR)
}

/// Streams the document slots of a raw file.
pub(crate) fn stream_raw<'permit>(
    path: &Path,
    format: RawFormat,
    permit: &'permit mut Permit<'permit>,
) -> Result<Box<dyn Iterator<Item = Result<RawDocument, DatasetError>> + 'permit>, DatasetError> {
    permit()?;
    let file = fsutil::open_regular(path).map_err(super::io_error(path))?;
    let reader = LineReader::new(file);
    let path = path.to_path_buf();
    Ok(match format {
        RawFormat::Jsonl => Box::new(JsonlIter {
            reader,
            path,
            permit,
            line: Vec::new(),
            ordinal: 0,
        }),
        RawFormat::EndoftextDelimited => Box::new(EndoftextIter {
            reader,
            path,
            permit,
            line: Vec::new(),
            doc: Vec::new(),
            doc_start: None,
            ordinal: 0,
        }),
    })
}

struct JsonlIter<'permit> {
    reader: LineReader,
    path: PathBuf,
    permit: &'permit mut Permit<'permit>,
    line: Vec<u8>,
    ordinal: u64,
}

impl Iterator for JsonlIter<'_> {
    type Item = Result<RawDocument, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Err(error) = (self.permit)() {
                return Some(Err(error));
            }
            let start = match self.reader.next_line(&mut self.line) {
                Ok(Some(start)) => start,
                Ok(None) => return None,
                Err(e) => return Some(Err(io_error(&self.path, e))),
            };
            let line = strip_newline(&self.line);
            if is_blank(line) {
                continue; // blank lines are separators, not documents
            }
            let content = match std::str::from_utf8(line) {
                Err(_) => RawContent::Malformed { utf8: true },
                Ok(text) => match serde_json::from_str::<FixtureLine>(text) {
                    Ok(parsed) => RawContent::Json(parsed),
                    Err(_) => RawContent::Malformed { utf8: false },
                },
            };
            let doc = RawDocument {
                ordinal: self.ordinal,
                start,
                len: line.len() as u32,
                content,
                terminated: false,
            };
            self.ordinal += 1;
            return Some(Ok(doc));
        }
    }
}

struct EndoftextIter<'permit> {
    reader: LineReader,
    path: PathBuf,
    permit: &'permit mut Permit<'permit>,
    line: Vec<u8>,
    /// Raw bytes of the current document, line terminators included.
    doc: Vec<u8>,
    doc_start: Option<u64>,
    ordinal: u64,
}

impl EndoftextIter<'_> {
    /// Emits the buffered document `[start, reader.pos)`, trimming ASCII
    /// whitespace from both ends; interior whitespace is preserved verbatim.
    fn emit(&mut self, start: u64, terminated: bool) -> RawDocument {
        let doc = &self.doc;
        let ordinal = self.ordinal;
        self.ordinal += 1;
        let Some(first) = doc.iter().position(|b| !b.is_ascii_whitespace()) else {
            return RawDocument {
                ordinal,
                start,
                len: 0,
                content: RawContent::Text(String::new()),
                terminated,
            };
        };
        let last = doc
            .iter()
            .rposition(|b| !b.is_ascii_whitespace())
            .unwrap_or(first);
        let content = match std::str::from_utf8(&doc[first..=last]) {
            Ok(text) => RawContent::Text(text.to_string()),
            Err(_) => RawContent::Malformed { utf8: true },
        };
        RawDocument {
            ordinal,
            start: start + first as u64,
            len: (last - first + 1) as u32,
            content,
            terminated,
        }
    }
}

impl Iterator for EndoftextIter<'_> {
    type Item = Result<RawDocument, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Err(error) = (self.permit)() {
                return Some(Err(error));
            }
            match self.reader.next_line(&mut self.line) {
                Err(e) => return Some(Err(io_error(&self.path, e))),
                Ok(None) => {
                    // Trailing slot after the last separator: a whitespace-only tail is
                    // not a document.
                    let start = self.doc_start.take()?;
                    if self.doc.iter().all(|b| b.is_ascii_whitespace()) {
                        return None;
                    }
                    return Some(Ok(self.emit(start, false)));
                }
                Ok(Some(start)) => {
                    if is_separator(&self.line) {
                        let doc = match self.doc_start.take() {
                            Some(start) => self.emit(start, true),
                            None => {
                                // Empty slot between two separators.
                                let ordinal = self.ordinal;
                                self.ordinal += 1;
                                RawDocument {
                                    ordinal,
                                    start,
                                    len: 0,
                                    content: RawContent::Text(String::new()),
                                    terminated: true,
                                }
                            }
                        };
                        return Some(Ok(doc));
                    }
                    if self.doc_start.is_none() {
                        self.doc_start = Some(start);
                        self.doc.clear();
                    }
                    self.doc.extend_from_slice(&self.line);
                    if self.doc.len() > MAX_DOCUMENT_BYTES {
                        return Some(Err(DatasetError::UnexpectedFormat(format!(
                            "document at offset {} in {} exceeds {MAX_DOCUMENT_BYTES} bytes",
                            start,
                            self.path.display()
                        ))));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::super::download::unrestricted;
    use super::*;

    fn collect(bytes: &[u8], format: RawFormat) -> Vec<RawDocument> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw.txt");
        std::fs::write(&path, bytes).unwrap();
        stream_raw(&path, format, &mut unrestricted)
            .unwrap()
            .map(|d| d.unwrap())
            .collect()
    }

    #[allow(clippy::panic)]
    fn text(doc: &RawDocument) -> &str {
        match &doc.content {
            RawContent::Text(t) => t,
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[test]
    fn endoftext_documents_are_trimmed_and_offsets_are_exact() {
        let raw = b"First story.\nSecond line.\n<|endoftext|>\n\n<|endoftext|>\nSecond story.\n<|endoftext|>\n";
        let docs = collect(raw, RawFormat::EndoftextDelimited);
        assert_eq!(docs.len(), 3);
        assert_eq!(text(&docs[0]), "First story.\nSecond line.");
        assert_eq!(
            &raw[docs[0].start as usize..(docs[0].start + u64::from(docs[0].len)) as usize],
            b"First story.\nSecond line."
        );
        assert_eq!(docs[1].len, 0);
        assert_eq!(text(&docs[2]), "Second story.");
        assert_eq!(
            docs[2].start,
            raw.len() as u64 - b"Second story.\n<|endoftext|>\n".len() as u64
        );
        assert_eq!(
            docs.iter().map(|d| d.ordinal).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn endoftext_without_trailing_separator_keeps_the_last_document() {
        let docs = collect(b"A.\n<|endoftext|>\nB.", RawFormat::EndoftextDelimited);
        assert_eq!(docs.len(), 2);
        assert_eq!(text(&docs[1]), "B.");
    }

    #[test]
    fn endoftext_rejects_oversized_documents_and_invalid_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.txt");
        std::fs::write(&path, vec![b'x'; MAX_DOCUMENT_BYTES + 1]).unwrap();
        let err = stream_raw(&path, RawFormat::EndoftextDelimited, &mut unrestricted)
            .unwrap()
            .next()
            .unwrap();
        assert!(matches!(err, Err(DatasetError::UnexpectedFormat(_))));

        let path = dir.path().join("bad.txt");
        std::fs::write(&path, b"a\xffb\n<|endoftext|>\n").unwrap();
        let docs = collect(b"a\xffb\n<|endoftext|>\n", RawFormat::EndoftextDelimited);
        assert!(matches!(
            docs[0].content,
            RawContent::Malformed { utf8: true }
        ));
    }

    #[test]
    fn jsonl_skips_blank_lines_and_flags_malformed_lines() {
        let raw =
            b"{\"id\":\"a\",\"text\":\"hi\"}\n\nnot json\n\xff\n{\"id\":\"b\",\"text\":\"yo\"}\n";
        let docs = collect(raw, RawFormat::Jsonl);
        assert_eq!(docs.len(), 4, "skip only the blank line");
        assert!(
            matches!(&docs[0].content, RawContent::Json(l) if l.id == "a" && l.text == "hi"),
            "keep the first valid row"
        );
        assert!(
            matches!(docs[1].content, RawContent::Malformed { utf8: false }),
            "retain a slot for malformed JSON"
        );
        assert!(
            matches!(docs[2].content, RawContent::Malformed { utf8: true }),
            "retain a slot for invalid UTF-8"
        );
        assert_eq!(
            &raw[docs[0].start as usize..(docs[0].start + u64::from(docs[0].len)) as usize],
            b"{\"id\":\"a\",\"text\":\"hi\"}",
            "the index range excludes the newline"
        );
        assert!(
            matches!(&docs[3].content, RawContent::Json(l) if l.id == "b" && l.text == "yo"),
            "continue reading after malformed rows"
        );
    }

    #[test]
    fn strip_newline_handles_crlf() {
        assert_eq!(strip_newline(b"a\r\n"), b"a");
        assert_eq!(strip_newline(b"a\n"), b"a");
        assert_eq!(strip_newline(b"a"), b"a");
    }
}
