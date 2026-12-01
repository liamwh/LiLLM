//! Original post-training tasks and deterministic training-story conversion.

mod story;

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{
    dataset::{Split, fsutil},
    tokenizer::{BpeTokenizer, SpecialToken},
};

pub use story::{StoryConstraint, StoryInstruction, StoryScore, story_instructions};

const FIXTURE: &[u8] = include_bytes!("../../../fixtures/posttraining/v1.json");
/// Provenance identifier for the committed post-training examples.
pub const POSTTRAIN_FORMAT: &str = "lillm.posttraining-fixture.v1";
/// Deterministic story continuation instruction template version.
pub const CONTINUATION_FORMAT: &str = "lillm.story-continuation.v1";

/// One local preference task; the chosen response is also an SFT target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreferenceExample {
    /// Stable source ID.
    pub id: String,
    /// Split by underlying prompt, never by response.
    pub split: Split,
    /// User-facing instruction.
    pub prompt: String,
    /// Preferred response.
    pub chosen: String,
    /// Distinct response which violates a constraint.
    pub rejected: String,
    /// Rule used for bounded verification of generated samples.
    pub reward: StoryConstraint,
}

/// The versioned original preference, instruction and reward fixture.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct PostTrainingFixture {
    /// Fixture manifest format.
    pub format: String,
    /// Redistribution licence.
    pub licence: String,
    /// Original source description.
    pub origin: String,
    examples: Vec<PreferenceExample>,
}

impl PostTrainingFixture {
    /// Validates and loads the small committed fixture, without I/O or a download.
    pub fn load() -> Result<Self, FixtureError> {
        let fixture: Self = serde_json::from_slice(FIXTURE)?;
        let mut ids = HashSet::new();
        let mut prompts = HashSet::new();
        let mut responses = HashSet::new();
        let mut present = [false; 3];
        if fixture.format != POSTTRAIN_FORMAT || fixture.licence != "Apache-2.0" {
            return Err(FixtureError::Invalid("fixture provenance".into()));
        }
        for item in &fixture.examples {
            present[item.split.code() as usize] = true;
            if !ids.insert(item.id.as_str())
                || !prompts.insert(item.prompt.as_str())
                || !responses.insert(item.chosen.as_str())
                || !responses.insert(item.rejected.as_str())
                || item.prompt.trim().is_empty()
                || item.prompt.contains(&item.chosen)
                || item.prompt.contains(&item.rejected)
                || item.reward.score(&item.chosen) != StoryScore::Satisfied
                || item.reward.score(&item.rejected) != StoryScore::ConstraintMiss
            {
                return Err(FixtureError::Invalid(item.id.clone()));
            }
        }
        if !present.into_iter().all(|is_present| is_present) {
            return Err(FixtureError::Invalid("missing fixture split".into()));
        }
        Ok(fixture)
    }

    /// Digest for reproducible fixture lineage.
    pub fn digest(&self) -> String {
        fsutil::sha256_hex(FIXTURE)
    }

    /// Examples belonging to one split.
    pub fn examples(&self, split: Split) -> impl Iterator<Item = &PreferenceExample> {
        self.examples.iter().filter(move |item| item.split == split)
    }
}

/// A shifted one-row SFT example (usable for either response in DPO as well).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponseTokens {
    /// Sequence excluding its final EOS (the final target).
    pub input_ids: Vec<i32>,
    /// Next-token IDs, aligned to `input_ids`.
    pub target_ids: Vec<i32>,
    /// Active targets start immediately after ASSISTANT and include SEP and EOS.
    pub loss_mask: Vec<bool>,
}

/// Encodes `BOS USER prompt SEP ASSISTANT response SEP EOS`. This fixture
/// format inserts the control IDs directly and never interprets literal text
/// as controls. Oversize and empty examples are errors, never truncated.
pub fn encode_response(
    tokenizer: &BpeTokenizer,
    prompt: &str,
    response: &str,
    max_slots: usize,
) -> Result<ResponseTokens, FixtureError> {
    const MAX_TEXT_BYTES: usize = 8 << 20;
    if prompt.trim().is_empty()
        || response.trim().is_empty()
        || prompt.len() > MAX_TEXT_BYTES
        || response.len() > MAX_TEXT_BYTES
    {
        return Err(FixtureError::Invalid(
            "empty or oversized prompt/response".into(),
        ));
    }
    let prompt = tokenizer.encode(prompt);
    let response = tokenizer.encode(response);
    let first_label = prompt.len() + 4;
    let slots = first_label + response.len() + 1;
    if response.is_empty() || slots > max_slots {
        return Err(FixtureError::Invalid(
            "encoded response exceeds its context or has no targets".into(),
        ));
    }
    let mut input_ids = Vec::with_capacity(slots);
    input_ids.extend([SpecialToken::Bos.id(), SpecialToken::User.id()].map(i32::from));
    input_ids.extend(prompt.into_iter().map(i32::from));
    input_ids.extend([SpecialToken::Sep.id(), SpecialToken::Assistant.id()].map(i32::from));
    input_ids.extend(response.into_iter().map(i32::from));
    input_ids.push(i32::from(SpecialToken::Sep.id()));
    let mut target_ids = Vec::with_capacity(slots);
    target_ids.extend_from_slice(&input_ids[1..]);
    target_ids.push(i32::from(SpecialToken::Eos.id()));
    let mut loss_mask = vec![false; slots];
    loss_mask[first_label - 1..].fill(true);
    Ok(ResponseTokens {
        input_ids,
        target_ids,
        loss_mask,
    })
}

/// Invalid fixture metadata or a response that cannot be represented.
#[derive(Debug, thiserror::Error)]
pub enum FixtureError {
    /// Invalid example or fixture metadata.
    #[error("invalid post-training fixture: {0}")]
    Invalid(String),
    /// Malformed committed JSON.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests;
