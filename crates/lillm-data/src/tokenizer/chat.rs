//! Chat templates: fixed control-token layouts for multi-turn text, rendered
//! as token ids and with the assistant response spans used for SFT masks.
//!
//! Control ids are inserted programmatically; message content is encoded with
//! [`BpeTokenizer::encode`](super::BpeTokenizer::encode), so no content can
//! inject a control token. Both templates encode each message as independent
//! pieces (role marker, content, terminator), which keeps the content's token
//! range exactly `encode(content)` regardless of what the content starts with.
//! Decoding a rendered sequence and re-encoding it with
//! [`SpecialTokenPolicy::All`](super::SpecialTokenPolicy::All) reproduces the
//! same ids whenever no pre-token could span a piece boundary: always true for
//! the LiLLM layout (pieces are separated by control ids) and true for the Qwen
//! layout unless the content starts with a whitespace character, which would
//! join the role line's newline.

use serde::{Deserialize, Serialize};

use super::BpeTokenizer;
use super::specials::SpecialToken;

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    /// System instructions.
    System,
    /// User turn.
    User,
    /// Assistant turn.
    Assistant,
}

impl ChatRole {
    /// Role marker of the LiLLM layout.
    pub const fn marker(self) -> SpecialToken {
        match self {
            ChatRole::System => SpecialToken::System,
            ChatRole::User => SpecialToken::User,
            ChatRole::Assistant => SpecialToken::Assistant,
        }
    }

    /// Role word of the Qwen layout (`"system"`, `"user"`, `"assistant"`).
    pub const fn name(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
        }
    }
}

/// One chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatMessage<'a> {
    /// Author.
    pub role: ChatRole,
    /// Literal text; never interpreted as control tokens.
    pub content: &'a str,
}

impl<'a> ChatMessage<'a> {
    /// New message.
    pub const fn new(role: ChatRole, content: &'a str) -> Self {
        Self { role, content }
    }
}

/// Half-open token range `[start, end)`.
pub type Span = (usize, usize);

/// Chat layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplate {
    /// LiLLM layout: `BOS USER <user text> SEP ASSISTANT <assistant text> SEP EOS`
    /// with an optional leading `SYSTEM <system text> SEP`. Messages are
    /// rendered in the order given; each is `marker content SEP`; the sequence
    /// ends with EOS.
    Lillm,
    /// Qwen-compatible layout: `<|im_start|>role\n...<|im_end|>\n` per message
    /// with no trailing EOS, exactly as Qwen's own chat template. The control
    /// ids are BOS (`<|im_start|>` under the Qwen profile) and SEP
    /// (`<|im_end|>`); the role is the literal text `role\n`.
    Qwen,
}

impl ChatTemplate {
    /// The template that belongs to `profile`.
    pub const fn for_profile(profile: super::PretokenizerProfile) -> Self {
        match profile {
            super::PretokenizerProfile::LillmDefault => ChatTemplate::Lillm,
            super::PretokenizerProfile::Qwen2 => ChatTemplate::Qwen,
        }
    }

    /// Appends the encoding of `message` to `ids` and returns the token range
    /// of its content.
    fn push_message(
        self,
        tokenizer: &BpeTokenizer,
        message: &ChatMessage<'_>,
        ids: &mut Vec<u16>,
    ) -> Span {
        match self {
            ChatTemplate::Lillm => {
                ids.push(message.role.marker().id());
                let start = ids.len();
                ids.extend(tokenizer.encode(message.content));
                let end = ids.len();
                ids.push(tokenizer.sep_id());
                (start, end)
            }
            ChatTemplate::Qwen => {
                ids.push(tokenizer.bos_id());
                let role_line = format!("{}\n", message.role.name());
                ids.extend(tokenizer.encode(&role_line));
                let start = ids.len();
                ids.extend(tokenizer.encode(message.content));
                let end = ids.len();
                ids.push(tokenizer.sep_id());
                ids.extend(tokenizer.encode("\n"));
                (start, end)
            }
        }
    }

    /// Renders `messages` as token ids.
    pub fn render(self, tokenizer: &BpeTokenizer, messages: &[ChatMessage<'_>]) -> Vec<u16> {
        let mut ids = Vec::new();
        if self == ChatTemplate::Lillm {
            ids.push(tokenizer.bos_id());
        }
        for message in messages {
            self.push_message(tokenizer, message, &mut ids);
        }
        if self == ChatTemplate::Lillm {
            ids.push(tokenizer.eos_id());
        }
        ids
    }

    /// Token ranges of the assistant responses in [`render`](Self::render)
    /// output, in message order. Each span covers the response's content
    /// tokens followed by the end-of-turn control token (`SEP`), so the model
    /// learns to emit it; for the Qwen layout the literal newline after
    /// `<|im_end|>` is excluded.
    pub fn response_spans(
        self,
        tokenizer: &BpeTokenizer,
        messages: &[ChatMessage<'_>],
    ) -> Vec<Span> {
        let mut ids = Vec::new();
        if self == ChatTemplate::Lillm {
            ids.push(tokenizer.bos_id());
        }
        let mut spans = Vec::new();
        for message in messages {
            let (start, end) = self.push_message(tokenizer, message, &mut ids);
            if message.role == ChatRole::Assistant {
                spans.push((start, end + 1));
            }
        }
        spans
    }
}
