//! Pre-tokenisation profiles: deterministic regex segmentation, shared by
//! training and encoding so that both see exactly the same byte pieces.
//!
//! Pre-tokens are non-empty slices of the input on UTF-8 character boundaries.
//! Merges never cross a pre-token boundary (spec §3.2, [R24], [R31]). Each
//! profile's pattern is a leftmost-first alternation that covers every
//! character, so consecutive pre-tokens reconstruct the input byte for byte.
//! The patterns are the ones used by the Hugging Face `tokenizers` `Split`
//! pre-tokenizer of the corresponding reference tokenizers, which lets the same
//! regex be stored in `tokenizer.json` (see [`super::hf`]).

use std::sync::LazyLock;

use fancy_regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};

use super::{TokenizerError, specials::SpecialTokens};

/// GPT-2 pre-tokenisation pattern (the `LillmDefault` profile).
pub const LILLM_DEFAULT_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Qwen2/Qwen3 pre-tokenisation pattern (the `Qwen2` profile).
pub const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Backtracking budget for the regex engine. Both patterns backtrack at most
/// once per character of a whitespace run (`\s+(?!\S)` gives characters back
/// one at a time), so this bound is never reached by inputs that fit in memory;
/// it only exists so that an engine fault surfaces as an error instead of a hang.
const BACKTRACK_LIMIT: usize = 1_000_000_000;

static LILLM_DEFAULT: LazyLock<Result<Regex, String>> =
    LazyLock::new(|| compile(LILLM_DEFAULT_PATTERN));
static QWEN2: LazyLock<Result<Regex, String>> = LazyLock::new(|| compile(QWEN2_PATTERN));

fn compile(pattern: &str) -> Result<Regex, String> {
    RegexBuilder::new(pattern)
        .backtrack_limit(BACKTRACK_LIMIT)
        .build()
        .map_err(|error| error.to_string())
}

/// Pre-tokenisation profile: the regex segmentation rule a tokenizer was
/// trained and is encoded with, plus the control-token spellings that go with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PretokenizerProfile {
    /// GPT-2 pattern ([`LILLM_DEFAULT_PATTERN`]) with LiLLM's own spellings.
    #[default]
    LillmDefault,
    /// Qwen2/Qwen3 pattern ([`QWEN2_PATTERN`]) with Qwen's control-token spellings.
    Qwen2,
}

impl PretokenizerProfile {
    /// Both profiles.
    pub const ALL: [PretokenizerProfile; 2] = [
        PretokenizerProfile::LillmDefault,
        PretokenizerProfile::Qwen2,
    ];

    /// The regular expression, in the syntax of `fancy-regex` (identical to
    /// the string stored in `tokenizer.json` for Hugging Face `tokenizers`).
    pub const fn pattern(self) -> &'static str {
        match self {
            PretokenizerProfile::LillmDefault => LILLM_DEFAULT_PATTERN,
            PretokenizerProfile::Qwen2 => QWEN2_PATTERN,
        }
    }

    /// Control-token spellings that belong to this profile.
    pub const fn special_tokens(self) -> SpecialTokens {
        match self {
            PretokenizerProfile::LillmDefault => SpecialTokens::lillm(),
            PretokenizerProfile::Qwen2 => SpecialTokens::qwen(),
        }
    }

    /// Splits `text` into pre-tokens: the leftmost-first regex matches in
    /// order. Empty input yields no pieces.
    ///
    /// Errors are propagated from the regex engine (see [`BACKTRACK_LIMIT`]).
    pub fn pre_tokenize<'a>(&self, text: &'a str) -> Result<Vec<&'a str>, TokenizerError> {
        let regex = self.regex()?;
        let mut pieces = Vec::new();
        let mut end = 0;
        for found in regex.find_iter(text) {
            let found = found.map_err(|error| TokenizerError::Regex(error.to_string()))?;
            let (start, stop) = (found.start(), found.end());
            if stop == start {
                continue;
            }
            if start > end {
                // Not expected (the patterns cover every character), but kept
                // for parity with Hugging Face's `Isolated` split behaviour:
                // an uncovered gap becomes its own pre-token.
                pieces.push(&text[end..start]);
            }
            pieces.push(&text[start..stop]);
            end = stop;
        }
        if end < text.len() {
            pieces.push(&text[end..]);
        }
        Ok(pieces)
    }

    fn regex(self) -> Result<&'static Regex, TokenizerError> {
        let cell = match self {
            PretokenizerProfile::LillmDefault => &LILLM_DEFAULT,
            PretokenizerProfile::Qwen2 => &QWEN2,
        };
        cell.as_ref()
            .map_err(|error| TokenizerError::Regex(error.clone()))
    }
}
