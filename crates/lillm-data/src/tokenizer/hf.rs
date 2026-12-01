//! Persistence: `tokenizer.json` in the Hugging Face `tokenizers` schema plus
//! the `lillm.tokenizer.v1` `manifest.json`, written atomically and reloaded
//! with strict validation.
//!
//! # Hugging Face compatibility decision
//!
//! LiLLM's rules are fully expressible in the HF `tokenizers` format, so no
//! separate `tokenizer.lillm.json` version is needed. `tokenizer.json` is a
//! ByteLevel BPE `Tokenizer` with `version: "1.0"`:
//!
//! * `pre_tokenizer`: `Sequence` of `Split` (`{"Regex": pattern}`, behaviour
//!   `Isolated`, `invert: false`) and `ByteLevel` (`add_prefix_space: false`,
//!   `trim_offsets: true`, `use_regex: false`). Two details follow the crate's
//!   actual serde schema (`tokenizers` 0.23.2) rather than the usual prose:
//!   the pattern is the externally tagged `{"Regex": "..."}` form and the
//!   `Split` field is named `invert`.
//! * `model`: `BPE` with `vocab` (byte-level strings to ids), `merges` as
//!   `"left right"` strings in rank order, and every optional feature off
//!   (`unk_token`, `dropout`, `byte_fallback`, `ignore_merges`, ...). The seven
//!   control spellings are part of `vocab` at ids `256..=262`, exactly as GPT-2
//!   and Qwen ship their special tokens; HF assigns added tokens the id their
//!   vocabulary entry carries.
//! * `added_tokens`: the seven control tokens with `special: true`. HF's
//!   `encode` recognises them in text by default; `set_encode_special_tokens(true)`
//!   makes it treat them as literal text, which is LiLLM's `encode`.
//! * `decoder`: `ByteLevel`.
//!
//! LiLLM uses identity byte ids (id = byte value) and raw bytes internally. The
//! GPT-2 byte-to-unicode alphabet ([R31]) appears only as the serialisation
//! encoding of token strings inside `tokenizer.json`.
//!
//! The manifest records the format version, the SHA-256 of `tokenizer.json`,
//! actual and requested vocabulary sizes, profile and regex, the control
//! spelling map, source dataset, training timestamp, corpus fingerprint, the
//! full merge list with counts and the trainer configuration. [`load`] rejects
//! any file pair whose hash, structure or semantics differ from what `save`
//! writes, so a reloaded tokenizer is byte-for-byte the saved one.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::pretokenize::PretokenizerProfile;
use super::specials::{SpecialToken, SpecialTokens};
use super::trainer::TrainReport;
use super::{BpeTokenizer, FIRST_LEARNED_ID, SourceDataset, TokenizerError};

/// Value of `manifest.format`.
pub const MANIFEST_FORMAT: &str = "lillm.tokenizer.v1";
/// File name of the HF-schema tokenizer inside the directory.
pub const TOKENIZER_JSON_FILE: &str = "tokenizer.json";
/// File name of the manifest inside the directory.
pub const MANIFEST_JSON_FILE: &str = "manifest.json";

/// GPT-2 byte-level alphabet (byte to visible character), used only to
/// serialise token strings for Hugging Face `tokenizers` [R31].
static BYTE_CHARS: LazyLock<[char; 256]> = LazyLock::new(|| {
    let mut table = ['\0'; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        *slot = byte_char(byte as u8);
    }
    table
});

/// Inverse of [`BYTE_CHARS`].
static CHAR_BYTES: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
    BYTE_CHARS
        .iter()
        .enumerate()
        .map(|(byte, &character)| (character, byte as u8))
        .collect()
});

/// `bytes_to_unicode` of the GPT-2 encoder: printable bytes `!`..`~`,
/// `¡`..`¬` and `®`..`ÿ` map to themselves; the other 68 bytes map to
/// `U+0100 + n` in byte order (`n` counting the non-printable bytes).
const fn byte_char(byte: u8) -> char {
    match byte {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => byte as char,
        0x00..=0x20 => match char::from_u32(0x100 + byte as u32) {
            Some(character) => character,
            None => '\u{FFFD}',
        },
        0x7F..=0xA0 => match char::from_u32(0x121 + (byte - 0x7F) as u32) {
            Some(character) => character,
            None => '\u{FFFD}',
        },
        0xAD => '\u{143}',
    }
}

/// Map raw bytes to the reversible GPT-2 byte-level Unicode alphabet used
/// by the Hugging Face tokenizer JSON and Qwen3 GGUF vocabulary.
pub fn byte_level_string(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&byte| BYTE_CHARS[usize::from(byte)])
        .collect()
}

/// Bytes of a byte-level string; `None` if it contains a character outside the
/// alphabet.
pub(crate) fn byte_level_bytes(text: &str) -> Option<Vec<u8>> {
    text.chars()
        .map(|character| CHAR_BYTES.get(&character).copied())
        .collect()
}

/// Provenance and content description stored next to `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerManifest {
    /// Always [`MANIFEST_FORMAT`].
    pub format: String,
    /// File name of the tokenizer this manifest describes.
    pub tokenizer_json_file: String,
    /// Lower-case hex SHA-256 of the `tokenizer.json` bytes.
    pub tokenizer_json_sha256: String,
    /// Actual vocabulary size (bytes + control tokens + merges).
    pub vocab_size: usize,
    /// Number of learned merges (`vocab_size - 263`).
    pub merge_count: usize,
    /// Pre-tokenisation profile.
    pub profile: PretokenizerProfile,
    /// The profile's regular expression, as stored in `tokenizer.json`.
    pub pretokenizer_regex: String,
    /// Always `"identity"`: ids `0..=255` are the byte values.
    pub byte_ids: String,
    /// Control-token spellings by token.
    pub special_tokens: BTreeMap<SpecialToken, String>,
    /// Dataset the tokenizer was trained from, if recorded.
    pub source_dataset: Option<SourceDataset>,
    /// Training timestamp, if known.
    pub trained_at: Option<Timestamp>,
    /// Merge list with counts, stop reason, corpus fingerprint, trainer configuration.
    pub training: TrainReport,
}

fn io_error(path: &Path, source: std::io::Error) -> TokenizerError {
    TokenizerError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Writes `bytes` to `path` through a temporary file in the same directory,
/// fsync, then rename, so readers never observe a partial file.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), TokenizerError> {
    let temporary = PathBuf::from(format!("{}.{}.tmp", path.display(), std::process::id()));
    let write = || -> std::io::Result<()> {
        let mut file = File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)
    };
    if let Err(source) = write() {
        drop(std::fs::remove_file(&temporary));
        return Err(io_error(path, source));
    }
    Ok(())
}

fn fsync_dir(dir: &Path) -> Result<(), TokenizerError> {
    File::open(dir)
        .and_then(|directory| directory.sync_all())
        .map_err(|source| io_error(dir, source))
}

fn tokenizer_json_value(tokenizer: &BpeTokenizer) -> Value {
    let specials = tokenizer.specials;
    let added_tokens: Vec<Value> = specials
        .iter()
        .map(|(token, spelling)| {
            json!({
                "id": token.id(),
                "content": spelling,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    let mut vocab = Map::new();
    for id in 0..tokenizer.vocab_size() {
        let id = id as u16;
        let key = match SpecialToken::from_id(id) {
            Some(token) => specials.get(token).to_owned(),
            None => byte_level_string(&tokenizer.vocab[usize::from(id)]),
        };
        vocab.insert(key, Value::from(u64::from(id)));
    }
    let merges: Vec<Value> = tokenizer
        .merges()
        .iter()
        .map(|merge| {
            Value::String(format!(
                "{} {}",
                byte_level_string(&tokenizer.vocab[usize::from(merge.left)]),
                byte_level_string(&tokenizer.vocab[usize::from(merge.right)])
            ))
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": tokenizer.profile.pattern() },
                    "behavior": "Isolated",
                    "invert": false,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false,
                },
            ],
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false,
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges,
        },
    })
}

fn build_manifest(tokenizer: &BpeTokenizer, tokenizer_json_sha256: String) -> TokenizerManifest {
    TokenizerManifest {
        format: MANIFEST_FORMAT.to_owned(),
        tokenizer_json_file: TOKENIZER_JSON_FILE.to_owned(),
        tokenizer_json_sha256,
        vocab_size: tokenizer.vocab_size(),
        merge_count: tokenizer.merges().len(),
        profile: tokenizer.profile,
        pretokenizer_regex: tokenizer.profile.pattern().to_owned(),
        byte_ids: "identity".to_owned(),
        special_tokens: tokenizer
            .specials
            .iter()
            .map(|(token, spelling)| (token, spelling.to_owned()))
            .collect(),
        source_dataset: tokenizer.source_dataset.clone(),
        trained_at: tokenizer.trained_at,
        training: tokenizer.report.clone(),
    }
}

fn invalid_json(path: &Path, reason: impl Into<String>) -> TokenizerError {
    TokenizerError::InvalidTokenizerJson {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

type Parsed = (Vec<Vec<u8>>, Vec<(u16, u16)>);

fn object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{what} must be an object"))
}

fn field<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a Value, String> {
    object
        .get(key)
        .ok_or_else(|| format!("missing field `{key}`"))
}

fn str_field<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    field(object, key)?
        .as_str()
        .ok_or_else(|| format!("`{key}` must be a string"))
}

fn bool_field(object: &Map<String, Value>, key: &str) -> Result<bool, String> {
    field(object, key)?
        .as_bool()
        .ok_or_else(|| format!("`{key}` must be a boolean"))
}

fn is_null(object: &Map<String, Value>, key: &str) -> Result<(), String> {
    match field(object, key)? {
        Value::Null => Ok(()),
        _ => Err(format!("`{key}` must be null")),
    }
}

fn is_false(object: &Map<String, Value>, key: &str) -> Result<(), String> {
    match bool_field(object, key)? {
        false => Ok(()),
        true => Err(format!("`{key}` must be false")),
    }
}

/// Validates that `bytes` is a `tokenizer.json` with exactly the structure
/// [`tokenizer_json_value`] writes for `profile`, and returns the text-token
/// bytes by id (empty for control ids) with the merge pairs in rank order.
fn parse_tokenizer_json(
    bytes: &[u8],
    profile: PretokenizerProfile,
    specials: SpecialTokens,
    path: &Path,
) -> Result<Parsed, TokenizerError> {
    let parsed = (|| -> Result<Parsed, String> {
        let root: Value =
            serde_json::from_slice(bytes).map_err(|error| format!("invalid JSON: {error}"))?;
        let root = object(&root, "top level")?;
        if str_field(root, "version")? != "1.0" {
            return Err("`version` must be \"1.0\"".into());
        }
        for key in ["truncation", "padding", "normalizer", "post_processor"] {
            is_null(root, key)?;
        }

        // added_tokens: exactly the seven control tokens, special, unmodified.
        let added = field(root, "added_tokens")?
            .as_array()
            .ok_or("`added_tokens` must be an array")?;
        let mut seen = [false; 7];
        for entry in added {
            let entry = object(entry, "added token")?;
            let id = field(entry, "id")?
                .as_u64()
                .filter(|id| *id <= u64::from(u16::MAX))
                .ok_or("added token `id` must be an integer below 65536")?;
            let token = SpecialToken::from_id(id as u16).ok_or_else(|| {
                format!("added token id {id} is outside the reserved control range")
            })?;
            if str_field(entry, "content")? != specials.get(token) {
                return Err(format!(
                    "added token {} has an unexpected spelling",
                    token.name()
                ));
            }
            if !bool_field(entry, "special")? {
                return Err(format!("added token {} must be special", token.name()));
            }
            for key in ["single_word", "lstrip", "rstrip", "normalized"] {
                is_false(entry, key)?;
            }
            seen[token.index()] = true;
        }
        if seen.iter().any(|&present| !present) {
            return Err("`added_tokens` must list all seven control tokens".into());
        }

        // pre_tokenizer: Sequence[Split(Regex, Isolated), ByteLevel].
        let pre_tokenizer = object(field(root, "pre_tokenizer")?, "`pre_tokenizer`")?;
        if str_field(pre_tokenizer, "type")? != "Sequence" {
            return Err("`pre_tokenizer.type` must be \"Sequence\"".into());
        }
        let parts = field(pre_tokenizer, "pretokenizers")?
            .as_array()
            .filter(|parts| parts.len() == 2)
            .ok_or("`pre_tokenizer.pretokenizers` must have exactly two entries")?;
        let split = object(&parts[0], "first pre-tokenizer")?;
        if str_field(split, "type")? != "Split" {
            return Err("the first pre-tokenizer must be \"Split\"".into());
        }
        let pattern = object(field(split, "pattern")?, "`pattern`")?;
        if pattern.len() != 1 || str_field(pattern, "Regex")? != profile.pattern() {
            return Err("`Split.pattern` must be `{\"Regex\": <profile regex>}`".into());
        }
        if str_field(split, "behavior")? != "Isolated" {
            return Err("`Split.behavior` must be \"Isolated\"".into());
        }
        is_false(split, "invert")?;
        let byte_level = object(&parts[1], "second pre-tokenizer")?;
        if str_field(byte_level, "type")? != "ByteLevel" {
            return Err("the second pre-tokenizer must be \"ByteLevel\"".into());
        }
        is_false(byte_level, "add_prefix_space")?;
        is_false(byte_level, "use_regex")?;

        // decoder: ByteLevel (does not affect ids).
        match field(root, "decoder")? {
            Value::Null => {}
            decoder => {
                if str_field(object(decoder, "`decoder`")?, "type")? != "ByteLevel" {
                    return Err("`decoder.type` must be \"ByteLevel\"".into());
                }
            }
        }

        // model: plain BPE with every optional feature off.
        let model = object(field(root, "model")?, "`model`")?;
        if str_field(model, "type")? != "BPE" {
            return Err("`model.type` must be \"BPE\"".into());
        }
        for key in [
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
        ] {
            is_null(model, key)?;
        }
        for key in ["fuse_unk", "byte_fallback", "ignore_merges"] {
            is_false(model, key)?;
        }

        // vocab: contiguous ids; bytes 0..=255 identity; control spellings.
        let vocab = object(field(model, "vocab")?, "`model.vocab`")?;
        let mut slots: Vec<Option<Vec<u8>>> = Vec::new();
        let mut string_to_id: HashMap<&str, u16> = HashMap::new();
        for (key, value) in vocab {
            let id = value
                .as_u64()
                .filter(|id| *id < u64::from(u16::MAX))
                .ok_or_else(|| format!("vocab id for {key:?} must be an integer below 65535"))?;
            if id >= slots.len() as u64 {
                slots.resize(id as usize + 1, None);
            }
            let bytes = match SpecialToken::from_id(id as u16) {
                Some(token) => {
                    if key != specials.get(token) {
                        return Err(format!("vocab id {id} must spell {}", token.name()));
                    }
                    Vec::new()
                }
                None => {
                    string_to_id.insert(key, id as u16);
                    byte_level_bytes(key)
                        .filter(|bytes| !bytes.is_empty())
                        .ok_or_else(|| format!("vocab entry {key:?} is not a byte-level string"))?
                }
            };
            slots[id as usize] = Some(bytes);
        }
        if slots.iter().any(Option::is_none) {
            return Err("vocab ids must be contiguous from 0".into());
        }
        for byte in 0..256u32 {
            if slots[byte as usize].as_deref() != Some(&[byte as u8][..]) {
                return Err(format!("vocab id {byte} must be the byte symbol {byte}"));
            }
        }
        let bytes_of = |id: u16| -> Result<&[u8], String> {
            slots[usize::from(id)]
                .as_deref()
                .filter(|bytes| !bytes.is_empty())
                .ok_or_else(|| format!("id {id} is not a text token"))
        };

        // merges: every id >= 263 is produced by exactly one rule, in rank order.
        let merges = field(model, "merges")?
            .as_array()
            .ok_or("`model.merges` must be an array")?;
        let mut pairs = Vec::with_capacity(merges.len());
        for (rank, item) in merges.iter().enumerate() {
            let new_id = u16::try_from(rank)
                .ok()
                .and_then(|rank| FIRST_LEARNED_ID.checked_add(rank))
                .ok_or("too many merges for a u16 id space")?;
            let (left, right) = match item {
                Value::String(line) => {
                    let (left, right) =
                        line.split_once(' ').ok_or("merge must be \"left right\"")?;
                    (left, right)
                }
                Value::Array(parts) if parts.len() == 2 => {
                    let left = parts[0].as_str().ok_or("merge parts must be strings")?;
                    let right = parts[1].as_str().ok_or("merge parts must be strings")?;
                    (left, right)
                }
                _ => return Err("each merge must be \"left right\" or [left, right]".into()),
            };
            let lookup = |part: &str| -> Result<u16, String> {
                let id = *string_to_id
                    .get(part)
                    .ok_or_else(|| format!("merge part {part:?} is not in the vocabulary"))?;
                if id >= new_id {
                    return Err(format!("merge part {part:?} must exist before rank {rank}"));
                }
                Ok(id)
            };
            let (left, right) = (lookup(left)?, lookup(right)?);
            let mut expected = bytes_of(left)?.to_vec();
            expected.extend_from_slice(bytes_of(right)?);
            if bytes_of(new_id)? != expected.as_slice() {
                return Err(format!("vocab entry for rank {rank} must be left ++ right"));
            }
            pairs.push((left, right));
        }
        if FIRST_LEARNED_ID as usize + pairs.len() != slots.len() {
            return Err("every id >= 263 must be produced by exactly one merge".into());
        }
        let vocab = slots
            .into_iter()
            .map(|slot| slot.unwrap_or_default())
            .collect();
        Ok((vocab, pairs))
    })()
    .map_err(|reason| invalid_json(path, reason))?;
    Ok(parsed)
}

fn build_from_files(
    manifest: TokenizerManifest,
    json_bytes: &[u8],
    json_path: &Path,
    manifest_path: &Path,
) -> Result<BpeTokenizer, TokenizerError> {
    let invalid = |reason: String| TokenizerError::InvalidManifest {
        path: manifest_path.to_path_buf(),
        reason,
    };
    if manifest.format != MANIFEST_FORMAT {
        return Err(invalid(format!(
            "unsupported format {:?} (expected {MANIFEST_FORMAT:?})",
            manifest.format
        )));
    }
    if manifest.tokenizer_json_file != TOKENIZER_JSON_FILE {
        return Err(invalid(format!(
            "unsupported tokenizer file {:?}",
            manifest.tokenizer_json_file
        )));
    }
    let profile = manifest.profile;
    let specials = profile.special_tokens();
    let expected_specials: BTreeMap<SpecialToken, String> = specials
        .iter()
        .map(|(token, spelling)| (token, spelling.to_owned()))
        .collect();
    if manifest.special_tokens != expected_specials {
        return Err(invalid("special_tokens do not match the profile".into()));
    }
    if manifest.pretokenizer_regex != profile.pattern() {
        return Err(invalid(
            "pretokenizer_regex does not match the profile".into(),
        ));
    }
    if manifest.byte_ids != "identity" {
        return Err(invalid("byte_ids must be \"identity\"".into()));
    }
    let (vocab, pairs) = parse_tokenizer_json(json_bytes, profile, specials, json_path)?;
    let merge_count = pairs.len();
    if manifest.vocab_size != vocab.len() || manifest.merge_count != merge_count {
        return Err(invalid(format!(
            "manifest describes {} ids / {} merges but tokenizer.json has {} ids / {} merges",
            manifest.vocab_size,
            manifest.merge_count,
            vocab.len(),
            merge_count
        )));
    }
    let mut report: TrainReport = manifest.training;
    if report.merges.len() != merge_count
        || report.vocab_size != vocab.len()
        || report.requested_vocab_size < report.vocab_size
    {
        return Err(invalid(
            "training report is inconsistent with tokenizer.json".into(),
        ));
    }
    for (rank, (merge, &(left, right))) in report.merges.iter_mut().zip(&pairs).enumerate() {
        let new_id = FIRST_LEARNED_ID + rank as u16;
        if merge.left != left || merge.right != right || merge.new_id != new_id {
            return Err(invalid(format!(
                "merge record {rank} does not match tokenizer.json"
            )));
        }
        let mut expected = vocab[usize::from(left)].clone();
        expected.extend_from_slice(&vocab[usize::from(right)]);
        if merge.pair_bytes != expected {
            return Err(invalid(format!("merge record {rank} has wrong pair_bytes")));
        }
    }
    BpeTokenizer::build(
        vocab,
        report,
        profile,
        manifest.trained_at,
        manifest.source_dataset,
    )
}

impl BpeTokenizer {
    /// The canonical `tokenizer.json` bytes (compact JSON, Hugging Face
    /// `tokenizers` schema). Deterministic: the same tokenizer always yields
    /// the same bytes.
    pub fn tokenizer_json(&self) -> Result<Vec<u8>, TokenizerError> {
        let value = tokenizer_json_value(self);
        serde_json::to_vec(&value).map_err(|error| TokenizerError::Serialization {
            path: PathBuf::from(TOKENIZER_JSON_FILE),
            reason: error.to_string(),
        })
    }

    /// SHA-256 of the canonical `tokenizer.json` bytes: a content digest of
    /// vocabulary, merges, control spellings and profile (independent of
    /// provenance and timestamps). Equal to the hex `tokenizer_json_sha256`
    /// in the manifest.
    pub fn digest(&self) -> Result<[u8; 32], TokenizerError> {
        let json = self.tokenizer_json()?;
        Ok(Sha256::digest(json).into())
    }

    /// The manifest that [`save`](Self::save) would write.
    pub fn manifest(&self) -> Result<TokenizerManifest, TokenizerError> {
        let digest = self.digest()?;
        Ok(build_manifest(self, hex::encode(digest)))
    }

    /// Writes `tokenizer.json` and `manifest.json` into `dir` (created if
    /// needed). Each file is written to a temporary file, fsynced and renamed
    /// into place; the directory is fsynced last. The manifest is written after
    /// the tokenizer it hashes, so an interrupted save leaves either the old
    /// pair or a manifest whose hash no longer matches (which [`load`]
    /// rejects) rather than a silently inconsistent pair.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<TokenizerManifest, TokenizerError> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).map_err(|source| io_error(dir, source))?;
        let json = self.tokenizer_json()?;
        let manifest = build_manifest(self, hex::encode(Sha256::digest(&json)));
        let json_path = dir.join(TOKENIZER_JSON_FILE);
        write_atomic(&json_path, &json)?;
        let mut manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|error| {
            TokenizerError::Serialization {
                path: dir.join(MANIFEST_JSON_FILE),
                reason: error.to_string(),
            }
        })?;
        manifest_bytes.push(b'\n');
        write_atomic(&dir.join(MANIFEST_JSON_FILE), &manifest_bytes)?;
        fsync_dir(dir)?;
        Ok(manifest)
    }

    /// Loads a tokenizer saved by [`save`](Self::save): checks the manifest
    /// format, the SHA-256 of `tokenizer.json` and the exact structure of both
    /// files, then rebuilds the tokenizer. A loaded tokenizer encodes exactly
    /// like the saved one.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let dir = dir.as_ref();
        let manifest_path = dir.join(MANIFEST_JSON_FILE);
        let json_path = dir.join(TOKENIZER_JSON_FILE);
        let manifest_bytes =
            fs::read(&manifest_path).map_err(|source| io_error(&manifest_path, source))?;
        let json_bytes = fs::read(&json_path).map_err(|source| io_error(&json_path, source))?;
        Self::decode_saved(&json_bytes, &manifest_bytes, &json_path, &manifest_path)
    }

    /// Validate and load the canonical tokenizer and manifest from supplied
    /// bytes. Callers with a trusted directory descriptor can perform the
    /// reads themselves; no path named in the payload is opened.
    pub fn from_saved_bytes(json: &[u8], manifest: &[u8]) -> Result<Self, TokenizerError> {
        Self::decode_saved(
            json,
            manifest,
            Path::new(TOKENIZER_JSON_FILE),
            Path::new(MANIFEST_JSON_FILE),
        )
    }

    fn decode_saved(
        json_bytes: &[u8],
        manifest_bytes: &[u8],
        json_path: &Path,
        manifest_path: &Path,
    ) -> Result<Self, TokenizerError> {
        let manifest: TokenizerManifest =
            serde_json::from_slice(manifest_bytes).map_err(|error| {
                TokenizerError::InvalidManifest {
                    path: manifest_path.to_path_buf(),
                    reason: error.to_string(),
                }
            })?;
        let actual = hex::encode(Sha256::digest(json_bytes));
        if actual != manifest.tokenizer_json_sha256 {
            return Err(TokenizerError::HashMismatch {
                path: json_path.to_path_buf(),
                expected: manifest.tokenizer_json_sha256,
                actual,
            });
        }
        build_from_files(manifest, json_bytes, json_path, manifest_path)
    }
}
