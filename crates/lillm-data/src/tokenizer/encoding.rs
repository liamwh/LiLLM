//! Rank-ordered merge application (the core of encoding) and byte-exact
//! decoding helpers: the incremental UTF-8 stream decoder and its error type.
//!
//! # Encoding rule
//!
//! Encoding a pre-token replays the learned merges on it in rank order. With
//! `r(a, b)` the rank of merge rule `(a, b)` (`None` if the pair was never
//! merged) the rule is:
//!
//! ```text
//! repeat
//!   find the adjacent pair (s[i], s[i+1]) with the minimal r(s[i], s[i+1])
//!   replace every non-overlapping occurrence of that pair, left to right,
//!   by the rule's result token
//! until no adjacent pair has a rule
//! ```
//!
//! This is exactly what training did to every pre-token, so the encoder
//! reproduces the training-time segmentation. It is *not* greedy longest-match
//! against the vocabulary: a longer vocabulary entry is never preferred over an
//! earlier merge. Merges never cross pre-token boundaries because encoding runs
//! per pre-token.
//!
//! The implementation keeps the same semantics as the naive loop while doing
//! `O(L log L)` work for a pre-token of `L` bytes: adjacent mergeable pairs are
//! kept in a min-heap ordered by `(rank, position)`, so equal-rank overlapping
//! occurrences (e.g. `aaa` with rule `(a, a)`) are consumed leftmost first and
//! the overlapping neighbour is discarded, which yields `aa` + `a`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Adjacent pair of token ids.
pub(crate) type Pair = (u16, u16);

/// Merge rules of a tokenizer: pair to rank, and rank to rule.
#[derive(Debug, Clone, Default)]
pub(crate) struct MergeTable {
    rules: Vec<(u16, u16, u16)>,
    ranks: HashMap<Pair, u32>,
}

impl MergeTable {
    /// Empty table (no merges: every byte is its own token).
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Appends rule `(left, right) -> new_id` with the next rank.
    pub(crate) fn push(&mut self, left: u16, right: u16, new_id: u16) {
        let rank = self.rules.len() as u32;
        self.ranks.insert((left, right), rank);
        self.rules.push((left, right, new_id));
    }

    /// Number of rules.
    pub(crate) fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether there are no rules.
    pub(crate) fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Rank of rule `(a, b)`, if it exists.
    pub(crate) fn rank(&self, pair: Pair) -> Option<u32> {
        self.ranks.get(&pair).copied()
    }

    /// Rule at `rank`: `(left, right, new_id)`.
    pub(crate) fn rule(&self, rank: u32) -> (u16, u16, u16) {
        self.rules[rank as usize]
    }
}

/// Scratch buffers for encoding one pre-token at a time without re-allocating.
#[derive(Debug, Default)]
pub(crate) struct WordEncoder {
    symbols: Vec<u16>,
    prev: Vec<usize>,
    next: Vec<usize>,
    alive: Vec<bool>,
    heap: BinaryHeap<Reverse<(u32, usize)>>,
}

/// Linked-list terminator for `prev` / `next`.
const NONE: usize = usize::MAX;

impl WordEncoder {
    /// New encoder with empty buffers.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Encodes one pre-token and appends its ids to `out`.
    pub(crate) fn encode(&mut self, bytes: &[u8], table: &MergeTable, out: &mut Vec<u16>) {
        let n = bytes.len();
        if n < 2 || table.is_empty() {
            out.extend(bytes.iter().map(|&byte| u16::from(byte)));
            return;
        }
        self.symbols.clear();
        self.symbols.extend(bytes.iter().map(|&byte| u16::from(byte)));
        self.prev.clear();
        self.prev.extend((0..n).map(|i| i.wrapping_sub(1)));
        self.next.clear();
        self.next.extend(0..n);
        self.next[n - 1] = NONE;
        self.alive.clear();
        self.alive.resize(n, true);
        self.heap.clear();
        for (i, window) in self.symbols.windows(2).enumerate() {
            if let Some(rank) = table.rank((window[0], window[1])) {
                self.heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, pos))) = self.heap.pop() {
            if !self.alive[pos] {
                continue;
            }
            let right = self.next[pos];
            if right == NONE || table.rank((self.symbols[pos], self.symbols[right])) != Some(rank) {
                continue;
            }
            let (_, _, new_id) = table.rule(rank);
            self.symbols[pos] = new_id;
            self.alive[right] = false;
            let after = self.next[right];
            self.next[pos] = after;
            if after != NONE {
                self.prev[after] = pos;
            }
            let before = self.prev[pos];
            if before != NONE {
                if let Some(rank) = table.rank((self.symbols[before], self.symbols[pos])) {
                    self.heap.push(Reverse((rank, before)));
                }
            }
            if after != NONE {
                if let Some(rank) = table.rank((self.symbols[pos], self.symbols[after])) {
                    self.heap.push(Reverse((rank, pos)));
                }
            }
        }
        let mut i = 0;
        while i != NONE {
            out.push(self.symbols[i]);
            i = self.next[i];
        }
    }
}

/// What the incremental UTF-8 decoder does with an invalid byte sequence.
///
/// A sequence that is merely *incomplete* at the end of the current chunk is
/// never invalid: it is buffered until the continuation bytes arrive, so a
/// chunk boundary can never produce a replacement character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InvalidBytePolicy {
    /// Replace each maximal invalid subsequence with U+FFFD, as
    /// `String::from_utf8_lossy` does.
    Replace,
    /// Return [`DecodeError::InvalidUtf8`] for the first invalid subsequence
    /// (or for a truncated sequence when the stream ends).
    #[default]
    Error,
}

/// Failures of decoding token ids back to text.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DecodeError {
    /// The id is not in the vocabulary.
    #[error("token id {id} is not in the vocabulary ({vocab_size} ids)")]
    UnknownTokenId {
        /// The offending id.
        id: u16,
        /// Size of the vocabulary the id was checked against.
        vocab_size: usize,
    },
    /// A control token was decoded without `allow_special = true`.
    #[error("control token {id} (`{spelling}`) is not allowed: decode with allow_special = true")]
    SpecialTokenNotAllowed {
        /// The offending control id.
        id: u16,
        /// Its spelling.
        spelling: String,
    },
    /// The decoded bytes are not valid UTF-8.
    #[error("decoded bytes are not valid UTF-8 at byte {valid_up_to}{}", match .error_len { None => " (truncated multi-byte sequence)".to_owned(), Some(len) => format!(" ({len} invalid bytes)") })]
    InvalidUtf8 {
        /// Number of valid bytes that precede the invalid sequence.
        valid_up_to: usize,
        /// Length of the invalid sequence, or `None` when the input ended in
        /// the middle of a multi-byte sequence.
        error_len: Option<usize>,
    },
}

/// Incremental UTF-8 decoder for token streams.
///
/// Feed it the bytes of each new token with [`push`](Self::push); it returns
/// every character that is complete and buffers a trailing partial sequence
/// until its continuation bytes arrive. At the end of the stream call
/// [`finish`](Self::finish) to flush or reject a truncated sequence.
#[derive(Debug)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
    policy: InvalidBytePolicy,
}

impl Utf8StreamDecoder {
    /// New decoder with an empty buffer.
    pub fn new(policy: InvalidBytePolicy) -> Self {
        Self {
            pending: Vec::new(),
            policy,
        }
    }

    /// Buffers `chunk` and returns all characters that became complete.
    ///
    /// `DecodeError::InvalidUtf8::valid_up_to` counts from the start of the
    /// not-yet-emitted input (earlier chunks may have left bytes buffered).
    /// After an error the buffer is empty, so the decoder can be reused.
    pub fn push(&mut self, chunk: &[u8]) -> Result<String, DecodeError> {
        self.pending.extend_from_slice(chunk);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    return Ok(out);
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                        out.push_str(prefix);
                    }
                    self.pending.drain(..valid_up_to);
                    match (error.error_len(), self.policy) {
                        (None, _) => return Ok(out),
                        (Some(len), InvalidBytePolicy::Replace) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..len);
                        }
                        (Some(error_len), InvalidBytePolicy::Error) => {
                            self.pending.clear();
                            return Err(DecodeError::InvalidUtf8 {
                                valid_up_to,
                                error_len: Some(error_len),
                            });
                        }
                    }
                }
            }
        }
    }

    /// Ends the stream: rejects or replaces a sequence still buffered.
    pub fn finish(&mut self) -> Result<String, DecodeError> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        self.pending.clear();
        match self.policy {
            InvalidBytePolicy::Replace => Ok("\u{FFFD}".to_owned()),
            InvalidBytePolicy::Error => Err(DecodeError::InvalidUtf8 {
                valid_up_to: 0,
                error_len: None,
            }),
        }
    }

    /// Number of bytes buffered waiting for continuation bytes.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}
