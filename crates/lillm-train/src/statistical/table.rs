//! Sparse integer count tables and the versioned little-endian count file.
//!
//! # Layout
//!
//! Entries are sorted by `(history, target)`, so each history owns one
//! contiguous run [`Context`] and both lookups are binary searches. During a
//! fit, events accumulate in a hash map with checked `u64` increments; the
//! final sort makes the table, its file bytes and therefore its digest
//! independent of hash-map iteration order.
//!
//! # Keys
//!
//! A history of `n − 1` slots is packed oldest-first into bits 16 and above;
//! the full entry key appends the target in the low 16 bits. For a unigram the
//! history is the single constant `0`, giving one context that holds every
//! unigram frequency.
//!
//! # File
//!
//! All integers are little-endian: magic `LNC1`, `u32` version, `u8` order,
//! `u32` vocabulary, `u64` context count, then per context `u64` history,
//! `u64` total, `u32` length and that many `(u16 target, u64 count)` pairs.

use std::collections::HashMap;
use std::io::{self, Read, Write};

use super::{Order, StatisticalError};

/// Left-padding marker for history slots before a segment start. Every valid
/// token id is below `V ≤ 65 535`, so this value is never a token.
pub(super) const HISTORY_START: u16 = u16::MAX;
/// History slots carried by the highest order.
pub(super) const SLOTS: usize = 2;
/// On-disk magic; the numeric version follows it explicitly.
const MAGIC: &[u8; 4] = b"LNC1";
/// Count file schema version.
pub(super) const FORMAT_VERSION: u32 = 1;
const CONTEXT_BYTES: u64 = 8 + 8 + 4;
const ENTRY_BYTES: u64 = 2 + 8;

/// One history with its stored total and its contiguous entry run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Context {
    /// Packed history, oldest slot in the highest bits.
    pub history: u64,
    /// `c(h) = Σ_w c(h, w)`.
    pub total: u64,
    /// First entry index in the target and count vectors.
    pub start: u32,
    /// Number of entries in this context.
    pub len: u32,
}

/// Compact sorted count table of one order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Table {
    contexts: Vec<Context>,
    targets: Vec<u16>,
    counts: Vec<u64>,
}

/// Pack `SLOTS` history slots, oldest first; unused leading slots are ignored.
pub(super) fn pack_history(order: Order, slots: [u16; SLOTS]) -> u64 {
    match order {
        Order::Unigram => 0,
        Order::Bigram => u64::from(slots[1]),
        Order::Trigram => (u64::from(slots[0]) << 16) | u64::from(slots[1]),
    }
}

/// Inverse of [`pack_history`]; unused leading slots read as the start marker.
fn unpack_history(order: Order, packed: u64) -> [u16; SLOTS] {
    let low = (packed & 0xFFFF) as u16;
    match order {
        Order::Unigram => [HISTORY_START; SLOTS],
        Order::Bigram => [HISTORY_START, low],
        Order::Trigram => [(packed >> 16) as u16, low],
    }
}

/// Whether a packed history could have been produced by [`pack_history`] over
/// a stream with vocabulary `vocab`: markers only form a prefix, every other
/// slot is a token and at least the newest slot is a token.
fn valid_history(order: Order, packed: u64, vocab: u32) -> bool {
    if order == Order::Unigram {
        return packed == 0;
    }
    let slots = unpack_history(order, packed);
    let live = &slots[SLOTS - order.history_len()..];
    let mut tokens = 0;
    let mut marker_allowed = true;
    for &slot in live {
        if slot == HISTORY_START {
            if !marker_allowed {
                return false;
            }
        } else {
            marker_allowed = false;
            tokens += 1;
            if u32::from(slot) >= vocab {
                return false;
            }
        }
    }
    tokens >= 1
}

impl Table {
    /// Distinct `(history, target)` entries.
    pub(super) fn entries(&self) -> usize {
        self.counts.len()
    }

    /// Distinct histories.
    pub(super) fn contexts(&self) -> usize {
        self.contexts.len()
    }

    /// Heap bytes held by the three vectors, excluding spare capacity.
    pub(super) fn resident_bytes(&self) -> usize {
        self.contexts.len() * size_of::<Context>()
            + self.targets.len() * size_of::<u16>()
            + self.counts.len() * size_of::<u64>()
    }

    /// Context of a packed history, `None` when unseen.
    pub(super) fn context(&self, history: u64) -> Option<&Context> {
        self.contexts
            .binary_search_by_key(&history, |context| context.history)
            .ok()
            .map(|index| &self.contexts[index])
    }

    /// Stored `c(h)`, zero for an unseen history.
    pub(super) fn total(&self, history: u64) -> u64 {
        self.context(history).map_or(0, |context| context.total)
    }

    /// Checked `Σ_h c(h)`, the number of counted events.
    pub(super) fn total_events(&self) -> Option<u64> {
        self.contexts
            .iter()
            .try_fold(0u64, |sum, context| sum.checked_add(context.total))
    }

    /// `(target, count)` entries of `context` in ascending target order.
    pub(super) fn context_entries(
        &self,
        context: &Context,
    ) -> impl Iterator<Item = (u16, u64)> + '_ {
        let range = context.start as usize..context.start as usize + context.len as usize;
        self.targets[range.clone()]
            .iter()
            .copied()
            .zip(self.counts[range].iter().copied())
    }

    /// Target of the entry with the highest count inside `context`; equal
    /// counts resolve to the lowest id because entries are sorted.
    pub(super) fn argmax(&self, context: &Context) -> u16 {
        let entries = context.start as usize..context.start as usize + context.len as usize;
        let targets = &self.targets[entries.clone()];
        let counts = &self.counts[entries];
        let mut best = 0;
        for index in 1..targets.len() {
            if counts[index] > counts[best] {
                best = index;
            }
        }
        targets[best]
    }

    /// Stored `c(h, w)`, zero for an uncounted target.
    pub(super) fn count(&self, context: &Context, target: u16) -> u64 {
        let entries = context.start as usize..context.start as usize + context.len as usize;
        self.targets[entries]
            .binary_search(&target)
            .map_or(0, |index| self.counts[context.start as usize + index])
    }
}

/// Checked accumulation of one fit. The entry cap is enforced on every new
/// key so an oversized table fails as early as possible.
pub(super) struct Builder {
    counts: HashMap<u64, u64>,
    max_entries: Option<u64>,
}

impl Builder {
    pub(super) fn new(max_entries: Option<u64>) -> Self {
        Self {
            counts: HashMap::new(),
            max_entries,
        }
    }

    /// Count one event. `history` must already carry the start marker in its
    /// unused leading slots.
    pub(super) fn add(
        &mut self,
        order: Order,
        history: [u16; SLOTS],
        target: u16,
    ) -> Result<(), StatisticalError> {
        let key = (pack_history(order, history) << 16) | u64::from(target);
        let count = self.counts.entry(key).or_insert(0);
        *count = count
            .checked_add(1)
            .ok_or(StatisticalError::Overflow("sparse count"))?;
        if self
            .max_entries
            .is_some_and(|max| self.counts.len() as u64 > max)
        {
            return Err(StatisticalError::Limit("sparse table entries"));
        }
        Ok(())
    }

    /// Freeze the counts into a sorted table.
    pub(super) fn finish(self) -> Result<Table, StatisticalError> {
        let mut items: Vec<(u64, u64)> = self.counts.into_iter().collect();
        items.sort_unstable_by_key(|&(key, _)| key);
        let mut table = Table {
            contexts: Vec::new(),
            targets: Vec::with_capacity(items.len()),
            counts: Vec::with_capacity(items.len()),
        };
        let mut index = 0;
        while index < items.len() {
            let history = items[index].0 >> 16;
            let start = index;
            let mut total = 0u64;
            while index < items.len() && items[index].0 >> 16 == history {
                total = total
                    .checked_add(items[index].1)
                    .ok_or(StatisticalError::Overflow("context total"))?;
                // The low 16 bits of the key are exactly the target id.
                table.targets.push((items[index].0 & 0xFFFF) as u16);
                table.counts.push(items[index].1);
                index += 1;
            }
            table.contexts.push(Context {
                history,
                total,
                start: u32::try_from(start)
                    .map_err(|_| StatisticalError::Overflow("entry index"))?,
                len: u32::try_from(index - start)
                    .map_err(|_| StatisticalError::Overflow("context length"))?,
            });
        }
        Ok(table)
    }
}

/// Bounded little-endian reader that reports truncation instead of blocking
/// past the declared file length.
struct Reader<'a, R: Read> {
    inner: &'a mut R,
    remaining: u64,
}

impl<R: Read> Reader<'_, R> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], StatisticalError> {
        self.remaining = self
            .remaining
            .checked_sub(N as u64)
            .ok_or(StatisticalError::Invalid("counts file is truncated"))?;
        let mut buffer = [0; N];
        self.inner
            .read_exact(&mut buffer)
            .map_err(|_| StatisticalError::Invalid("counts file is truncated"))?;
        Ok(buffer)
    }
}

impl Table {
    /// Serialise the table in the module layout.
    pub(super) fn write_to(
        &self,
        order: Order,
        vocab: u32,
        out: &mut impl Write,
    ) -> io::Result<()> {
        out.write_all(MAGIC)?;
        out.write_all(&FORMAT_VERSION.to_le_bytes())?;
        out.write_all(&[order.n()])?;
        out.write_all(&vocab.to_le_bytes())?;
        out.write_all(&(self.contexts.len() as u64).to_le_bytes())?;
        for context in &self.contexts {
            out.write_all(&context.history.to_le_bytes())?;
            out.write_all(&context.total.to_le_bytes())?;
            out.write_all(&context.len.to_le_bytes())?;
            let entries = context.start as usize..context.start as usize + context.len as usize;
            for (target, count) in self.targets[entries.clone()]
                .iter()
                .zip(&self.counts[entries])
            {
                out.write_all(&target.to_le_bytes())?;
                out.write_all(&count.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Parse and fully validate a count file of exactly `len` bytes.
    pub(super) fn read_from(
        input: &mut impl Read,
        len: u64,
        order: Order,
        vocab: u32,
    ) -> Result<Table, StatisticalError> {
        let mut reader = Reader {
            inner: input,
            remaining: len,
        };
        if reader.take::<4>()? != *MAGIC
            || reader.take::<4>()? != FORMAT_VERSION.to_le_bytes()
            || reader.take::<1>()?[0] != order.n()
            || reader.take::<4>()? != vocab.to_le_bytes()
        {
            return Err(StatisticalError::Invalid(
                "counts file magic, version, order or vocabulary",
            ));
        }
        let context_count = u64::from_le_bytes(reader.take::<8>()?);
        if context_count == 0 || context_count.saturating_mul(CONTEXT_BYTES) > reader.remaining {
            return Err(StatisticalError::Invalid(
                "counts context table exceeds the file",
            ));
        }
        let mut table = Table::default();
        let mut entries = 0u64;
        let mut previous = None;
        for _ in 0..context_count {
            let history = u64::from_le_bytes(reader.take::<8>()?);
            let total = u64::from_le_bytes(reader.take::<8>()?);
            let len = u64::from(u32::from_le_bytes(reader.take::<4>()?));
            if previous.is_some_and(|p| p >= history) || !valid_history(order, history, vocab) {
                return Err(StatisticalError::Invalid(
                    "counts contexts are unsorted or hold an invalid history",
                ));
            }
            previous = Some(history);
            if len == 0
                || len > u64::from(vocab)
                || len.saturating_mul(ENTRY_BYTES) > reader.remaining
            {
                return Err(StatisticalError::Invalid(
                    "counts context length exceeds the vocabulary or the file",
                ));
            }
            let start = table.targets.len();
            let mut sum = 0u64;
            let mut previous_target = None;
            for _ in 0..len {
                let target = u16::from_le_bytes(reader.take::<2>()?);
                let count = u64::from_le_bytes(reader.take::<8>()?);
                if previous_target.is_some_and(|p| p >= target)
                    || u32::from(target) >= vocab
                    || count == 0
                {
                    return Err(StatisticalError::Invalid(
                        "counts targets are unsorted, out of range or zero",
                    ));
                }
                previous_target = Some(target);
                sum = sum
                    .checked_add(count)
                    .ok_or(StatisticalError::Overflow("context total"))?;
                table.targets.push(target);
                table.counts.push(count);
            }
            if sum != total {
                return Err(StatisticalError::Invalid(
                    "counts context total disagrees with its entries",
                ));
            }
            entries = entries
                .checked_add(len)
                .ok_or(StatisticalError::Overflow("entry count"))?;
            table.contexts.push(Context {
                history,
                total,
                start: u32::try_from(start)
                    .map_err(|_| StatisticalError::Overflow("entry index"))?,
                len: u32::try_from(len)
                    .map_err(|_| StatisticalError::Overflow("context length"))?,
            });
        }
        if reader.remaining != 0 || entries == 0 {
            return Err(StatisticalError::Invalid(
                "counts file has trailing bytes or no entries",
            ));
        }
        Ok(table)
    }
}
