//! Opt-in, immutable difficulty scores fitted only on eligible training text.

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    num::NonZeroU8,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    dataset::{Corpus, DatasetError, Split, fsutil},
    shards::{ShardManifest, ShardSet},
};

const MAGIC: &[u8; 8] = b"LLDIFF01";
const SCALE: u32 = 1_000_000;
const HEADER_LIMIT: usize = 64 << 10;
const DEFINITION: &str = "v1; Unicode alphanumeric, case-sensitive word runs; sentence boundaries .?! or LF, ignoring wordless spans; mean words per sentence, mean Unicode scalars per word, distinct words / max(words, 4), LZSS encoded bytes / UTF-8 bytes; wordless length features zero; LZSS-12/4, one previous hash candidate, greedy 3..18 byte match at distance <=4096, one flag byte per 8 commands, literal 1 byte, match 2 bytes, no header or trailer, lengths <8 bytes use ratio 1; four equal weights, train-only min-max to millionths, constant feature zero, all divisions floor; upper-inclusive nearest-rank quantiles, equal scores share the lowest matching bucket; canonical source index breaks ordering ties";

/// Frozen fit and quantile definitions. Source order is the corpus index order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DifficultyMetadata {
    /// Immutable corpus ID, not a mutable upstream branch.
    pub dataset_id: String,
    /// Scores always use the training split, including for a bounded prefix.
    pub split: Split,
    /// Digest of the entire ordered training document index.
    pub source_documents_sha256: String,
    /// Number of eligible training documents fitted and scored.
    pub documents: u64,
    /// Hash of the exact feature, normalisation and quantile algorithm.
    #[serde(with = "fsutil::digest32_serde")]
    pub algorithm_sha256: [u8; 32],
    /// Human-readable versioned feature definitions and tie/degeneracy rules.
    pub definition: String,
    /// Unicode version used by the word segmenter.
    pub unicode_version: (u8, u8, u8),
    /// Fitted feature minima in millionths, in definition order.
    pub minimum: [u64; 4],
    /// Fitted feature maxima in millionths, in definition order.
    pub maximum: [u64; 4],
    /// Upper-inclusive score boundaries for all but the last bucket.
    pub upper_bounds: Vec<u32>,
    /// Counts in ascending difficulty order, including empty buckets.
    pub bucket_counts: Vec<u64>,
}

/// Frozen scores and bucket assignments, indexed by source document ordinal.
#[derive(Debug)]
pub struct DifficultyScores {
    metadata: DifficultyMetadata,
    records: Vec<DifficultyScore>,
    digest: [u8; 32],
}

/// One source document's quantised score and zero-based bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DifficultyScore {
    /// Difficulty in millionths, in `0..=1_000_000`.
    pub score: u32,
    /// Bucket index, lower values indicate easier documents.
    pub bucket: u8,
}

impl DifficultyScores {
    /// Identity of the complete frozen scoring artefact, excluding its checksum trailer.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Frozen fit definitions, provenance and bucket counts.
    pub fn metadata(&self) -> &DifficultyMetadata {
        &self.metadata
    }

    /// Score and bucket at a zero-based ordinal in the eligible source prefix.
    pub fn score(&self, source_document: usize) -> Option<DifficultyScore> {
        self.records.get(source_document).copied()
    }

    /// Whether the fit was computed for exactly this training source.
    pub(crate) fn matches(&self, manifest: &ShardManifest) -> bool {
        manifest.split == Split::Train
            && manifest.dataset_id == self.metadata.dataset_id
            && manifest.source_documents_sha256 == self.metadata.source_documents_sha256
            && manifest.documents == self.metadata.documents
    }
}

/// Difficulty scoring or immutable cache validation failed.
#[derive(Debug, thiserror::Error)]
pub enum DifficultyError {
    /// The caller withheld permission to start the next unit of scoring work.
    #[error("difficulty preparation cancelled")]
    Cancelled,
    /// Only a nonempty training split belonging to the supplied corpus can be fitted.
    #[error("difficulty scores require the matching nonempty training split")]
    TrainingSplit,
    /// A frozen score artefact does not match the requested source or format.
    #[error("invalid difficulty score artefact: {0}")]
    Invalid(&'static str),
    /// A cache read or publication failed.
    #[error("{path}: {source}")]
    Io {
        /// Affected cache path.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// Source document validation or reading failed.
    #[error(transparent)]
    Dataset(#[from] DatasetError),
    /// Cache metadata could not be decoded or encoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

/// Loads frozen scores for this training source and bucket count without reading
/// corpus text or token shards. Reads at most the eligible document count of
/// fixed-size records and validates the fit metadata and complete checksum.
pub fn load_difficulty(
    cache_dir: &Path,
    shards: &ShardSet,
    bucket_count: NonZeroU8,
) -> Result<DifficultyScores, DifficultyError> {
    let (path, algorithm) = cache_key(cache_dir, shards, bucket_count)?;
    read_scores(&path, shards.manifest(), bucket_count, algorithm)
}

/// File name of the immutable difficulty cache for this training source and
/// bucket count. The worker publishes it beneath the preparation's
/// `difficulty/<bucket count>` directory. Nothing is fitted or written.
pub fn difficulty_cache_name(
    manifest: &ShardManifest,
    bucket_count: NonZeroU8,
) -> Result<String, DifficultyError> {
    document_count(manifest)?;
    let mut key = Sha256::new();
    key.update(MAGIC);
    key.update(algorithm());
    key.update(manifest.source_documents_sha256.as_bytes());
    key.update(manifest.documents.to_le_bytes());
    key.update([bucket_count.get()]);
    key.update(manifest.dataset_id.as_bytes());
    Ok(format!("{}.ldiff", hex::encode(key.finalize())))
}

/// Loads frozen scores for this training source and bucket count from an
/// already opened read-only descriptor of a regular file. No path is opened:
/// the caller decides how the descriptor was obtained, for example through a
/// symlink-free open beneath a trusted root, and supplies the validated
/// training shard manifest. Bounded and verified exactly like
/// [`load_difficulty`].
pub fn read_difficulty(
    file: File,
    manifest: &ShardManifest,
    bucket_count: NonZeroU8,
) -> Result<DifficultyScores, DifficultyError> {
    let path = Path::new("");
    if !file.metadata().map_err(io_error(path))?.is_file() {
        return Err(DifficultyError::Invalid("descriptor is not a regular file"));
    }
    read_scores_from(file, path, manifest, bucket_count, algorithm())
}

/// Uses an existing immutable fit or computes it from the eligible training
/// prefix only. The caller accounts for this optional work and may stop it
/// before any document or publication. Concurrent fits publish identical bytes
/// without replacing a winner; interrupted fits cannot expose partial scores.
pub fn prepare_difficulty(
    cache_dir: &Path,
    corpus: &Corpus,
    shards: &ShardSet,
    bucket_count: NonZeroU8,
    permit: &mut dyn FnMut() -> Result<(), DifficultyError>,
) -> Result<DifficultyScores, DifficultyError> {
    permit()?;
    let (path, algorithm) = cache_key(cache_dir, shards, bucket_count)?;
    let manifest = shards.manifest();
    let source = &corpus.manifest().splits[usize::from(Split::Train.code())];
    if corpus.manifest().dataset_id != manifest.dataset_id
        || source.documents_sha256 != manifest.source_documents_sha256
        || source.documents < manifest.documents
    {
        return Err(DifficultyError::TrainingSplit);
    }
    match read_scores(&path, manifest, bucket_count, algorithm) {
        Ok(scores) => return Ok(scores),
        Err(DifficultyError::Io { source, .. }) if source.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let count = document_count(manifest)?;
    let mut features = Vec::new();
    let mut lz = Lzss::default();
    let mut documents = corpus.documents(Split::Train)?;
    let mut minimum = [u64::MAX; 4];
    let mut maximum = [0; 4];
    for _ in 0..count {
        permit()?;
        let doc = documents.next().ok_or(DifficultyError::TrainingSplit)??;
        let values = signals(&doc.text, &mut lz);
        for (i, &value) in values.iter().enumerate() {
            minimum[i] = minimum[i].min(value);
            maximum[i] = maximum[i].max(value);
        }
        features.push(values);
    }
    permit()?;
    let scores: Vec<_> = features
        .into_iter()
        .map(|values| {
            let sum: u64 = values
                .into_iter()
                .enumerate()
                .map(|(i, value)| ratio(value - minimum[i], maximum[i] - minimum[i]))
                .sum();
            (sum / 4) as u32
        })
        .collect();
    let (upper_bounds, bucket_counts, records) = bucket_scores(&scores, bucket_count);
    let metadata = DifficultyMetadata {
        dataset_id: manifest.dataset_id.clone(),
        split: Split::Train,
        source_documents_sha256: manifest.source_documents_sha256.clone(),
        documents: manifest.documents,
        algorithm_sha256: algorithm,
        definition: DEFINITION.into(),
        unicode_version: char::UNICODE_VERSION,
        minimum,
        maximum,
        upper_bounds,
        bucket_counts,
    };
    permit()?;
    fs::create_dir_all(cache_dir).map_err(io_error(cache_dir))?;
    match write_scores(&path, &metadata, &records, permit) {
        Ok(digest) => Ok(DifficultyScores {
            metadata,
            records,
            digest,
        }),
        Err(DifficultyError::Io { source, .. })
            if source.kind() == io::ErrorKind::AlreadyExists =>
        {
            read_scores(&path, shards.manifest(), bucket_count, algorithm)
        }
        Err(error) => Err(error),
    }
}

fn document_count(manifest: &ShardManifest) -> Result<usize, DifficultyError> {
    usize::try_from(manifest.documents)
        .ok()
        .filter(|n| *n > 0 && manifest.split == Split::Train)
        .ok_or(DifficultyError::TrainingSplit)
}

// Hash of the exact feature, normalisation and quantile algorithm together
// with the Unicode version of the word segmenter.
fn algorithm() -> [u8; 32] {
    let (major, minor, patch) = char::UNICODE_VERSION;
    let mut hash = Sha256::new();
    hash.update(DEFINITION.as_bytes());
    hash.update([major, minor, patch]);
    hash.finalize().into()
}

fn cache_key(
    dir: &Path,
    shards: &ShardSet,
    buckets: NonZeroU8,
) -> Result<(PathBuf, [u8; 32]), DifficultyError> {
    Ok((
        dir.join(difficulty_cache_name(shards.manifest(), buckets)?),
        algorithm(),
    ))
}

fn read_scores(
    path: &Path,
    manifest: &ShardManifest,
    buckets: NonZeroU8,
    algorithm: [u8; 32],
) -> Result<DifficultyScores, DifficultyError> {
    let file = fsutil::open_regular(path).map_err(io_error(path))?;
    read_scores_from(file, path, manifest, buckets, algorithm)
}

// Shared by the path loader and callers holding an already opened descriptor.
// `path` only labels I/O failures.
fn read_scores_from(
    file: File,
    path: &Path,
    manifest: &ShardManifest,
    buckets: NonZeroU8,
    algorithm: [u8; 32],
) -> Result<DifficultyScores, DifficultyError> {
    let file_len = file.metadata().map_err(io_error(path))?.len();
    let count = document_count(manifest)?;
    let mut reader = BufReader::new(file);
    let mut prefix = [0; 12];
    reader.read_exact(&mut prefix).map_err(io_error(path))?;
    let header_len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
    if prefix[..8] != MAGIC[..]
        || header_len > HEADER_LIMIT
        || (count as u64)
            .checked_mul(5)
            .and_then(|n| n.checked_add(44 + header_len as u64))
            != Some(file_len)
    {
        return Err(DifficultyError::Invalid("file header or size"));
    }
    let mut h = Sha256::new();
    h.update(prefix);
    let mut header = vec![0; header_len];
    reader.read_exact(&mut header).map_err(io_error(path))?;
    h.update(&header);
    let metadata: DifficultyMetadata = serde_json::from_slice(&header)?;
    let n_buckets = usize::from(buckets.get());
    if metadata.algorithm_sha256 != algorithm
        || metadata.definition != DEFINITION
        || metadata.unicode_version != char::UNICODE_VERSION
        || metadata
            .minimum
            .iter()
            .zip(metadata.maximum)
            .any(|(&min, max)| min > max)
        || metadata.bucket_counts.len() != n_buckets
        || metadata.upper_bounds.len() != n_buckets - 1
        || !metadata.upper_bounds.is_sorted()
        || metadata.upper_bounds.last().is_some_and(|&n| n > SCALE)
    {
        return Err(DifficultyError::Invalid(
            "algorithm, fit or quantile metadata",
        ));
    }
    let mut records = Vec::new();
    let mut actual = vec![0; n_buckets];
    for _ in 0..count {
        let mut bytes = [0; 5];
        reader.read_exact(&mut bytes).map_err(io_error(path))?;
        h.update(bytes);
        let score = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let bucket = bytes[4];
        let expected = bucket_index(&metadata.upper_bounds, score);
        if score > SCALE || bucket != expected {
            return Err(DifficultyError::Invalid("score or bucket assignment"));
        }
        actual[usize::from(bucket)] += 1;
        records.push(DifficultyScore { score, bucket });
    }
    let mut digest = [0; 32];
    reader.read_exact(&mut digest).map_err(io_error(path))?;
    if <[u8; 32]>::from(h.finalize()) != digest
        || actual != metadata.bucket_counts
        || reader.read(&mut [0]).map_err(io_error(path))? != 0
    {
        return Err(DifficultyError::Invalid(
            "checksum, bucket count or trailing bytes",
        ));
    }
    let scores = DifficultyScores {
        metadata,
        records,
        digest,
    };
    if !scores.matches(manifest) {
        return Err(DifficultyError::Invalid("training source identity"));
    }
    Ok(scores)
}

fn write_scores(
    path: &Path,
    metadata: &DifficultyMetadata,
    records: &[DifficultyScore],
    permit: &mut dyn FnMut() -> Result<(), DifficultyError>,
) -> Result<[u8; 32], DifficultyError> {
    let header = serde_json::to_vec(metadata)?;
    if header.len() > HEADER_LIMIT {
        return Err(DifficultyError::Invalid("metadata exceeds cache bound"));
    }
    let (guard, file) = fsutil::create_tmp(path).map_err(io_error(path))?;
    let mut writer = BufWriter::new(file);
    let mut h = Sha256::new();
    let mut write = |bytes: &[u8]| {
        h.update(bytes);
        writer.write_all(bytes).map_err(io_error(path))
    };
    write(MAGIC)?;
    write(&(header.len() as u32).to_le_bytes())?;
    write(&header)?;
    for chunk in records.chunks(8192) {
        permit()?;
        for entry in chunk {
            write(&entry.score.to_le_bytes())?;
            write(&[entry.bucket])?;
        }
    }
    let digest: [u8; 32] = h.finalize().into();
    writer.write_all(&digest).map_err(io_error(path))?;
    let file = writer
        .into_inner()
        .map_err(|error| io_error(path)(error.into_error()))?;
    permit()?;
    fsutil::publish_new(guard, path, file).map_err(io_error(path))?;
    Ok(digest)
}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> DifficultyError + '_ {
    |source| DifficultyError::Io {
        path: path.into(),
        source,
    }
}

fn bucket_index(bounds: &[u32], score: u32) -> u8 {
    bounds.partition_point(|&upper| upper < score) as u8
}

fn bucket_scores(scores: &[u32], buckets: NonZeroU8) -> (Vec<u32>, Vec<u64>, Vec<DifficultyScore>) {
    let mut sorted = scores.to_vec();
    sorted.sort_unstable();
    let buckets = u64::from(buckets.get());
    let bounds: Vec<_> = (1..buckets)
        .filter_map(|i| {
            let rank =
                ((sorted.len() as u128 * u128::from(i)).div_ceil(u128::from(buckets))) as usize;
            rank.checked_sub(1).map(|rank| sorted[rank])
        })
        .collect();
    let mut counts = vec![0; buckets as usize];
    let records = scores
        .iter()
        .map(|&score| {
            let bucket = bucket_index(&bounds, score);
            counts[usize::from(bucket)] += 1;
            DifficultyScore { score, bucket }
        })
        .collect();
    (bounds, counts, records)
}

// Fixed-point floor(x / y * scale). u128 prevents scaling overflow.
fn ratio(x: u64, y: u64) -> u64 {
    if y == 0 {
        0
    } else {
        (u128::from(x) * u128::from(SCALE) / u128::from(y)) as u64
    }
}

fn signals(text: &str, lz: &mut Lzss) -> [u64; 4] {
    let mut unique = HashSet::new();
    let mut words = 0;
    let mut chars = 0;
    let mut sentences = 0;
    for sentence in text.split(['.', '?', '!', '\n']) {
        let before = words;
        for word in sentence
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            chars += word.chars().count() as u64;
            words += 1;
            unique.insert(word);
        }
        sentences += u64::from(words > before);
    }
    let compression = if text.len() < 8 {
        u64::from(SCALE)
    } else {
        ratio(lz.encoded_len(text.as_bytes()) as u64, text.len() as u64)
    };
    [
        ratio(words, sentences),
        ratio(chars, words),
        ratio(unique.len() as u64, words.max(4)),
        compression,
    ]
}

// Single-candidate LZSS size calculation. Reuse the hash table across
// documents, using generation stamps rather than clearing it per document.
struct Lzss {
    positions: Vec<(usize, usize)>,
    generation: usize,
}

impl Default for Lzss {
    fn default() -> Self {
        Self {
            positions: vec![(0, 0); 4096],
            generation: 0,
        }
    }
}

impl Lzss {
    fn encoded_len(&mut self, text: &[u8]) -> usize {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.positions.fill((0, 0));
            self.generation = 1;
        }
        let hash = |i: usize| {
            (usize::from(text[i]) * 251 + usize::from(text[i + 1]) * 31 + usize::from(text[i + 2]))
                & 4095
        };
        let mut i = 0;
        let mut bytes = 0;
        let mut commands = 0usize;
        while i < text.len() {
            let remaining = text.len() - i;
            let mut length = 1;
            if remaining >= 3 {
                let (generation, p) = self.positions[hash(i)];
                if generation == self.generation && i - p <= 4096 {
                    let limit = remaining.min(18);
                    let matched = (0..limit)
                        .take_while(|&j| text[p + j] == text[i + j])
                        .count();
                    if matched >= 3 {
                        length = matched;
                    }
                }
                for j in i..(i + length).min(text.len() - 2) {
                    self.positions[hash(j)] = (self.generation, j);
                }
            }
            i += length;
            bytes += if length == 1 { 1 } else { 2 };
            commands += 1;
        }
        bytes + commands.div_ceil(8)
    }
}

#[cfg(test)]
mod tests;
