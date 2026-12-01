use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::dataset::{Corpus, DatasetError, Document, Split};

/// The rubric applied to completions for one original story task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryConstraint {
    /// Expected whole-word character name, ASCII case insensitive.
    pub character: String,
    /// Expected whole final word before the final period, ASCII case insensitive.
    pub ending: String,
}

/// Bounded rubric outcome. Invalid samples are not accepted as near misses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoryScore {
    /// Blank, malformed, oversized or repetitive output.
    Invalid,
    /// Well-formed words but a character, format or ending constraint failed.
    ConstraintMiss,
    /// All objective fixture constraints passed; not a measure of story quality.
    Satisfied,
}

impl StoryScore {
    /// Scalar reward for local bounded rollout fixtures.
    pub const fn reward(self) -> f64 {
        match self {
            Self::Invalid => -1.0,
            Self::ConstraintMiss => 0.0,
            Self::Satisfied => 1.0,
        }
    }
}

impl StoryConstraint {
    /// Scores only short, two-sentence stories with bounded word repetition.
    /// Invalid UTF-8 bytes should be rejected before calling this UTF-8 interface.
    pub fn score(&self, text: &str) -> StoryScore {
        if text.len() > 512
            || text
                .chars()
                .any(|c| c.is_control() || c == char::REPLACEMENT_CHARACTER)
        {
            return StoryScore::Invalid;
        }
        let text = text.trim();
        if text.is_empty() {
            return StoryScore::Invalid;
        }
        let mut words = HashMap::new();
        let mut word_count = 0;
        let mut character_count = 0;
        for word in text
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty())
        {
            word_count += 1;
            character_count += usize::from(word.eq_ignore_ascii_case(&self.character));
            let count = words.entry(word.to_lowercase()).or_insert(0);
            *count += 1;
            if *count > 3 || character_count > 2 || word_count > 40 {
                return StoryScore::Invalid;
            }
        }
        let Some(body) = text.strip_suffix('.') else {
            return StoryScore::ConstraintMiss;
        };
        let correct_sentences = body.split_once('.').is_some_and(|(first, second)| {
            !second.contains('.')
                && [first, second].iter().all(|sentence| {
                    sentence
                        .split_whitespace()
                        .filter(|w| w.chars().any(char::is_alphabetic))
                        .count()
                        >= 3
                })
        });
        if character_count > 0
            && correct_sentences
            && !text.contains(['!', '?', ':', '<', '>'])
            && body
                .split_whitespace()
                .next_back()
                .is_some_and(|word| word.eq_ignore_ascii_case(&self.ending))
        {
            StoryScore::Satisfied
        } else {
            StoryScore::ConstraintMiss
        }
    }
}

/// One instruction derived from an indexed training document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoryInstruction {
    /// Stable training document identity.
    pub source_id: String,
    /// Source text digest.
    pub source_sha256: [u8; 32],
    /// Instruction and intentional continuation prefix.
    pub prompt: String,
    /// Remainder of the original story.
    pub response: String,
}

/// Converts only training stories. The first 12 words (or the first half of a
/// shorter story) are shown as continuation context; the remainder is the label.
/// One-word stories cannot yield a continuation and are excluded.
pub fn story_instructions(
    corpus: &Corpus,
) -> Result<impl Iterator<Item = Result<StoryInstruction, DatasetError>>, DatasetError> {
    Ok(corpus.documents(Split::Train)?.filter_map(|row| match row {
        Ok(row) => continuation(row).map(Ok),
        Err(error) => Some(Err(error)),
    }))
}

fn continuation(row: Document) -> Option<StoryInstruction> {
    let words = row.text.split_whitespace().count();
    if words < 2 {
        return None;
    }
    let context_words = (words / 2).min(12);
    let mut at_start = true;
    let split = row
        .text
        .char_indices()
        .filter_map(|(index, c)| {
            let whitespace = c.is_whitespace();
            let start = at_start && !whitespace;
            at_start = whitespace;
            start.then_some(index)
        })
        .nth(context_words)?;
    let (context, response) = row.text.split_at(split);
    Some(StoryInstruction {
        source_id: row.id,
        source_sha256: row.sha256,
        prompt: format!(
            "Continue the story below. Write only the continuation.\n\n{}",
            context.trim_end()
        ),
        response: response.to_owned(),
    })
}
