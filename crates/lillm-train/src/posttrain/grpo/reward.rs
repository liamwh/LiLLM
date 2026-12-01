//! Small verifiable English story constraints. This rubric is not a quality judge.

use std::collections::BTreeMap;

use lillm_data::dataset::Split;
use serde::{Deserialize, Serialize};

use crate::posttrain::PosttrainError;

/// One constraint and the story bounds promised by the corresponding prompt.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoryReward {
    /// A single ASCII name; it must appear as an entire word exactly once.
    pub character: String,
    /// Minimum accepted word count (at least two).
    pub min_words: usize,
    /// Maximum accepted word count (at most 128).
    pub max_words: usize,
    /// Case-sensitive literal story ending, including punctuation.
    pub ending: String,
}

/// One verifiable prompt, with a split that cannot change during rollout.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoryPrompt {
    /// Stable source fixture or story ID.
    pub id: String,
    /// Train, validation or final test; only train prompts can update a policy.
    pub split: Split,
    /// User-facing task (no control IDs).
    pub prompt: String,
    /// The verifiable rubric stated or implied by the task.
    pub reward: StoryReward,
}

/// Original reward prompts, versioned separately from supervised examples.
pub const STORY_REWARD_FIXTURE: &str = "lillm.story-reward.original.v1";

/// Original English story tasks. The held-out character and requested ending
/// are disjoint from training. As with the instruction fixture, licence is CC0.
#[must_use]
pub fn story_prompt_fixture(split: Split) -> Vec<StoryPrompt> {
    let rows: &[(&str, &str, &str)] = match split {
        Split::Train => &[
            ("bridge", "Mira", "The bridge held."),
            ("snow", "Ari", "Snow began to fall."),
        ],
        Split::Validation => &[("sun", "Fen", "Up came the sun.")],
        Split::Test => &[("path", "Bea", "The path led home.")],
    };
    rows.iter().map(|&(id, character, ending)| StoryPrompt {
        id: format!("{STORY_REWARD_FIXTURE}:{id}"),
        split,
        prompt: format!("Tell a story of 5 to 24 words. Name {character} once. Start with a capital letter and end with '{ending}'"),
        reward: StoryReward { character: character.into(), min_words: 5, max_words: 24, ending: ending.into() },
    }).collect()
}

/// Why a completion received no reward before scoring the story constraints.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InvalidCompletion {
    /// Invalid byte sequence or unexpected special token.
    Decode,
    /// Empty output, disallowed character, content stuffing or repetition.
    Text,
}

/// Independently recorded reward terms, each worth one quarter point.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct RewardComponents {
    /// The character name occurs once as a complete word.
    pub character: bool,
    /// Uppercase beginning and sentence-ending punctuation.
    pub format: bool,
    /// Length is within the requested interval.
    pub length: bool,
    /// Required case-sensitive ending occurs at a word boundary.
    pub ending: bool,
    /// Invalid completions receive no partial credit.
    pub invalid: Option<InvalidCompletion>,
}

impl RewardComponents {
    /// Scalar reward in `[0,1]`, after rejecting repetition/stuffing.
    #[must_use]
    pub fn total(self) -> f64 {
        [self.character, self.format, self.length, self.ending]
            .into_iter()
            .filter(|&value| value)
            .count() as f64
            / 4.0
    }

    pub(super) fn invalid(reason: InvalidCompletion) -> Self {
        Self {
            invalid: Some(reason),
            ..Self::default()
        }
    }
}

impl StoryReward {
    pub(super) fn validate(&self) -> Result<(), PosttrainError> {
        if self.character.is_empty()
            || self.character.len() > 32
            || !self.character.bytes().all(|b| b.is_ascii_alphabetic())
            || !(2..=128).contains(&self.min_words)
            || !(self.min_words..=128).contains(&self.max_words)
            || self.ending.len() > 128
            || !self.ending.starts_with(|c: char| c.is_ascii_alphabetic())
            || !self.ending.ends_with(['.', '!', '?'])
            || !is_story_ascii(&self.ending)
        {
            return Err(PosttrainError::Config(
                "invalid story reward character, word bounds or ending",
            ));
        }
        Ok(())
    }

    /// Check a decoded story. The original fixture intentionally accepts only
    /// printable ASCII English; controls, invisible code points, name loops,
    /// repeated nontrivial words and overlong outputs receive zero reward.
    #[must_use]
    pub fn score(&self, decoded: &str) -> RewardComponents {
        if decoded.len() > 1024 || !is_story_ascii(decoded) {
            return RewardComponents::invalid(InvalidCompletion::Text);
        }
        let text = decoded.trim();
        let mut words = BTreeMap::<String, usize>::new();
        let mut n = 0;
        for word in text
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            if !word.bytes().any(|b| b.is_ascii_alphabetic()) {
                continue;
            }
            *words.entry(word.to_ascii_lowercase()).or_default() += 1;
            n += 1;
        }
        let character_count = words
            .get(&self.character.to_ascii_lowercase())
            .copied()
            .unwrap_or(0);
        if n < 2
            || n > self.max_words
            || character_count > 1
            || words.len() * 2 < n
            || words
                .iter()
                .any(|(word, &count)| word.len() > 2 && count > 2)
        {
            return RewardComponents::invalid(InvalidCompletion::Text);
        }
        let ending = text.strip_suffix(&self.ending).is_some_and(|prefix| {
            prefix.is_empty() || prefix.ends_with(|c: char| !c.is_ascii_alphanumeric())
        });
        RewardComponents {
            character: character_count == 1,
            format: text.starts_with(|c: char| c.is_ascii_uppercase())
                && text.ends_with(['.', '!', '?']),
            length: n >= self.min_words,
            ending,
            invalid: None,
        }
    }
}

fn is_story_ascii(text: &str) -> bool {
    text.bytes().all(|c| matches!(c, b' '..=b'~' | b'\n'))
}
