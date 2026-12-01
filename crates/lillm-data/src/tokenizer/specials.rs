//! Reserved control tokens: the seven fixed ids `256..=262`, their per-profile
//! spellings, and the explicit policy a caller uses to recognise them in text.
//!
//! Control ids are never produced by ordinary text encoding (see
//! [`BpeTokenizer::encode`](super::BpeTokenizer::encode)); they are inserted
//! programmatically (chat templates, document framing) or recognised from text
//! only when a caller passes an explicit [`SpecialTokenPolicy`].

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{FIRST_SPECIAL_ID, LAST_SPECIAL_ID};

/// The seven reserved control tokens, in id order (`id = 256 + index`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecialToken {
    /// Padding filler; carries no meaning for the model.
    Pad,
    /// Beginning of a sequence / document.
    Bos,
    /// End of a sequence / document.
    Eos,
    /// The content that follows was written by the user.
    User,
    /// The content that follows was written by the assistant.
    Assistant,
    /// End of a turn (separator between messages).
    Sep,
    /// The content that follows is a system instruction.
    System,
}

impl SpecialToken {
    /// All seven tokens in ascending id order.
    pub const ALL: [SpecialToken; 7] = [
        SpecialToken::Pad,
        SpecialToken::Bos,
        SpecialToken::Eos,
        SpecialToken::User,
        SpecialToken::Assistant,
        SpecialToken::Sep,
        SpecialToken::System,
    ];

    /// Reserved id: `256 + index`.
    pub const fn id(self) -> u16 {
        FIRST_SPECIAL_ID + self as u16
    }

    /// Inverse of [`id`](Self::id): `None` for every id outside `256..=262`.
    pub const fn from_id(id: u16) -> Option<Self> {
        if id < FIRST_SPECIAL_ID || id > LAST_SPECIAL_ID {
            return None;
        }
        Some(Self::ALL[(id - FIRST_SPECIAL_ID) as usize])
    }

    /// Index in `0..7` (the id minus 256).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Upper-case name as used in the specification (`"PAD"`, `"SEP"`, ...).
    pub const fn name(self) -> &'static str {
        match self {
            SpecialToken::Pad => "PAD",
            SpecialToken::Bos => "BOS",
            SpecialToken::Eos => "EOS",
            SpecialToken::User => "USER",
            SpecialToken::Assistant => "ASSISTANT",
            SpecialToken::Sep => "SEP",
            SpecialToken::System => "SYSTEM",
        }
    }

    /// Spelling of this token under the given table.
    pub fn spelling(self, tokens: &SpecialTokens) -> &'static str {
        tokens.get(self)
    }
}

/// Spelling table for the seven reserved ids. Ids are identical for every
/// table; only the byte spellings differ.
///
/// All spellings are distinct and start with `<|` and end with `|>`, so none
/// of them can ever be learned as a single merge: both pre-tokenisation
/// profiles split `<|word|>` into at least `<|`, `word`, `|>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokens {
    pad: &'static str,
    bos: &'static str,
    eos: &'static str,
    user: &'static str,
    assistant: &'static str,
    sep: &'static str,
    system: &'static str,
}

impl SpecialTokens {
    /// LiLLM's own spellings: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|user|>`,
    /// `<|assistant|>`, `<|sep|>`, `<|system|>`.
    pub const fn lillm() -> Self {
        Self {
            pad: "<|pad|>",
            bos: "<|bos|>",
            eos: "<|eos|>",
            user: "<|user|>",
            assistant: "<|assistant|>",
            sep: "<|sep|>",
            system: "<|system|>",
        }
    }

    /// Spellings that match the Qwen2/Qwen3 control tokens llama.cpp expects:
    /// EOS is `<|endoftext|>`, SEP is `<|im_end|>` and BOS is `<|im_start|>`,
    /// the marker that opens every message in the Qwen chat layout
    /// `<|im_start|>role\n...<|im_end|>\n` (and is therefore also the first
    /// token of a rendered chat sequence). PAD and the three role markers keep
    /// LiLLM spellings that Qwen does not define; the role markers are not
    /// emitted by the Qwen chat layout, which carries the role as literal text.
    pub const fn qwen() -> Self {
        Self {
            pad: "<|pad|>",
            bos: "<|im_start|>",
            eos: "<|endoftext|>",
            user: "<|user|>",
            assistant: "<|assistant|>",
            sep: "<|im_end|>",
            system: "<|system|>",
        }
    }

    /// Spelling of `token`.
    pub fn get(self, token: SpecialToken) -> &'static str {
        match token {
            SpecialToken::Pad => self.pad,
            SpecialToken::Bos => self.bos,
            SpecialToken::Eos => self.eos,
            SpecialToken::User => self.user,
            SpecialToken::Assistant => self.assistant,
            SpecialToken::Sep => self.sep,
            SpecialToken::System => self.system,
        }
    }

    /// The token spelled `spelling`, if any.
    pub fn id_for_spelling(self, spelling: &str) -> Option<SpecialToken> {
        SpecialToken::ALL
            .into_iter()
            .find(|token| self.get(*token) == spelling)
    }

    /// Every `(token, spelling)` pair in id order.
    pub fn iter(self) -> impl Iterator<Item = (SpecialToken, &'static str)> {
        SpecialToken::ALL
            .into_iter()
            .map(move |token| (token, self.get(token)))
    }
}

/// Which control tokens a caller explicitly allows to be recognised by their
/// spelling in [`BpeTokenizer::encode_with_specials`](super::BpeTokenizer::encode_with_specials).
///
/// Untrusted text must always be encoded with
/// [`BpeTokenizer::encode`](super::BpeTokenizer::encode), which recognises no
/// spelling at all.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SpecialTokenPolicy {
    /// Recognise nothing: every byte is literal text (identical to `encode`).
    #[default]
    None,
    /// Recognise exactly the listed tokens; every other spelling stays literal.
    Only(BTreeSet<SpecialToken>),
    /// Recognise all seven reserved tokens.
    All,
}

impl SpecialTokenPolicy {
    /// Policy that recognises exactly `tokens`.
    pub fn only(tokens: impl IntoIterator<Item = SpecialToken>) -> Self {
        SpecialTokenPolicy::Only(tokens.into_iter().collect())
    }

    /// Whether `token` is recognised under this policy.
    pub fn permits(&self, token: SpecialToken) -> bool {
        match self {
            SpecialTokenPolicy::None => false,
            SpecialTokenPolicy::Only(set) => set.contains(&token),
            SpecialTokenPolicy::All => true,
        }
    }
}

impl std::fmt::Display for SpecialToken {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}
