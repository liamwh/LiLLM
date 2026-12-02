//! Local instruction/preference data and response-only next-token layouts.

use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::TensorData;
use lillm_core::model::ForwardInput;
use lillm_data::dataset::{Document, Split};
use lillm_data::tokenizer::{BpeTokenizer, ChatMessage, ChatRole, ChatTemplate};
use serde::{Deserialize, Serialize};

use super::PosttrainError;

/// Template and source version for the original bounded instruction data.
pub const INSTRUCTION_FIXTURE: &str = "lillm.instruction.original.v1";
/// Original fixture licence.
pub const INSTRUCTION_FIXTURE_LICENCE: &str = "CC0-1.0";
/// Deterministic story conversion rule identifier; the source licence is unchanged.
pub const STORY_CONVERSION_RULE: &str = "lillm.instruction.first-sentence-continuation.v1";

/// One instruction and its original supervised answer.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Instruction {
    /// Source story or fixture ID, shared by every derivative of that story.
    pub id: String,
    /// Source split, inherited rather than sampled independently for each task.
    pub split: Split,
    /// User prompt, without control tokens.
    pub prompt: String,
    /// Assistant response, without control tokens.
    pub response: String,
}

/// Construct a continuation from the first complete sentence of a training story.
/// The prefix is deliberately shown, and the remaining nonempty suffix is the target.
/// Returns `None` for a held-out story or a story with no suitable boundary.
#[must_use]
pub fn story_instruction(story: &Document) -> Option<Instruction> {
    if story.split != Split::Train {
        return None;
    }
    let text = story.text.trim();
    let (end, _) = text.char_indices().find(|&(i, c)| {
        matches!(c, '.' | '!' | '?') && text[i + 1..].starts_with(char::is_whitespace)
    })?;
    let (prefix, suffix) = text.split_at(end + 1);
    let suffix = suffix.trim();
    if !prefix.chars().any(char::is_alphabetic) || !suffix.chars().any(char::is_alphabetic) {
        return None;
    }
    Some(Instruction {
        id: story.id.clone(),
        split: story.split,
        prompt: format!("Continue this story:\n{prefix}"),
        response: suffix.to_owned(),
    })
}

/// One prompt with distinct chosen and rejected answers from the same source split.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preference {
    /// Source story or fixture ID.
    pub id: String,
    /// Source split inherited by both answers.
    pub split: Split,
    /// Shared user prompt.
    pub prompt: String,
    /// Preferred assistant answer.
    pub chosen: String,
    /// Less suitable assistant answer.
    pub rejected: String,
}

/// Original, split-disjoint preference examples. Negatives change the requested
/// character or ending, without a consistent length or formatting cue.
#[must_use]
pub fn preference_fixture(split: Split) -> Vec<Preference> {
    let rows: &[(&str, &str, &str, &str)] = match split {
        Split::Train => &[
            (
                "lamp",
                "Write a short story about Mira and a lamp.",
                "Mira lit the lamp. The moth found its way home.",
                "Lena lit the lamp. The moth found its way home.",
            ),
            (
                "boat",
                "Write a boat story ending with 'Safe at last.'",
                "The small boat reached the bay. Safe at last.",
                "The boat left the sheltered bay. Far from home.",
            ),
        ],
        Split::Validation => &[(
            "kite",
            "Write a short story about Niko and a kite.",
            "Niko freed the kite. It sailed over the hill.",
            "Rami freed the kite. It sailed over the hill.",
        )],
        Split::Test => &[(
            "bell",
            "Write a bell story ending with 'It rang again.'",
            "Rain filled the bell. The sun came out. It rang again.",
            "Rain filled the bell. The sun came out. It stayed quiet.",
        )],
    };
    rows.iter()
        .map(|&(id, prompt, chosen, rejected)| Preference {
            id: format!("{INSTRUCTION_FIXTURE}:{id}"),
            split,
            prompt: prompt.into(),
            chosen: chosen.into(),
            rejected: rejected.into(),
        })
        .collect()
}

/// Original instruction/response fixture using the preferred stories only.
#[must_use]
pub fn instruction_fixture(split: Split) -> Vec<Instruction> {
    preference_fixture(split)
        .into_iter()
        .map(|item| Instruction {
            id: item.id,
            split: item.split,
            prompt: item.prompt,
            response: item.chosen,
        })
        .collect()
}

/// One unpadded sequence of input IDs and target IDs, with a contiguous
/// response suffix. No truncation: an overflow is rejected rather than teach
/// an EOS after a response the model did not see.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseExample {
    tokens: Vec<u16>,
    prompt_len: usize,
}

impl ResponseExample {
    /// Prepare a single chat turn with explicit control IDs. The response includes
    /// SEP and, for LiLLM, the trailing EOS. Qwen's post-SEP formatting newline
    /// is not a response target and is omitted.
    pub fn from_chat(
        tokenizer: &BpeTokenizer,
        template: ChatTemplate,
        prompt: &str,
        response: &str,
        context: usize,
    ) -> Result<Self, PosttrainError> {
        if response.trim().is_empty() {
            return Err(PosttrainError::Data("empty assistant response"));
        }
        let prompt = encode_prompt(tokenizer, template, prompt)?;
        let mut response = tokenizer.encode(response);
        response.push(tokenizer.sep_id());
        if template == ChatTemplate::Lillm {
            response.push(tokenizer.eos_id());
        }
        Self::from_tokens(prompt, &response, context)
    }

    /// Construct from pre-tokenised prompt and nonempty response. Callers own
    /// control-token placement for this path (e.g. sampled GRPO completions).
    pub fn from_tokens(
        mut prompt: Vec<u16>,
        response: &[u16],
        context: usize,
    ) -> Result<Self, PosttrainError> {
        let prompt_len = prompt.len();
        if prompt_len == 0 || response.is_empty() {
            return Err(PosttrainError::Data("empty prompt or response targets"));
        }
        // There are N-1 prediction positions in an N-token sequence.
        if prompt_len
            .checked_add(response.len())
            .is_none_or(|n| n - 1 > context)
        {
            return Err(PosttrainError::Data(
                "response would exceed context; truncation is disabled",
            ));
        }
        prompt.extend_from_slice(response);
        Ok(Self {
            tokens: prompt,
            prompt_len,
        })
    }

    fn prompt(&self) -> &[u16] {
        &self.tokens[..self.prompt_len]
    }

    fn response(&self) -> &[u16] {
        &self.tokens[self.prompt_len..]
    }

    /// Full token sequence for provenance and mask visualisation.
    #[must_use]
    pub fn tokens(&self) -> &[u16] {
        &self.tokens
    }

    /// Offset of the first assistant target in the unshifted sequence.
    #[must_use]
    pub fn response_start(&self) -> usize {
        self.prompt_len
    }

    /// Shifted mask: output at position t predicts token t+1.
    pub fn target_mask(&self) -> impl ExactSizeIterator<Item = bool> + '_ {
        (1..self.tokens.len()).map(|i| i >= self.prompt_len)
    }
}

/// Chat prefix up to, but excluding, the first assistant response token.
pub(super) fn encode_prompt(
    tokenizer: &BpeTokenizer,
    template: ChatTemplate,
    prompt: &str,
) -> Result<Vec<u16>, PosttrainError> {
    if prompt.trim().is_empty() || template != ChatTemplate::for_profile(tokenizer.profile()) {
        return Err(PosttrainError::Data(
            "empty prompt or incompatible chat template",
        ));
    }
    let mut ids = template.render(tokenizer, &[ChatMessage::new(ChatRole::User, prompt)]);
    match template {
        ChatTemplate::Lillm => {
            ids.pop();
            ids.push(ChatRole::Assistant.marker().id());
        }
        ChatTemplate::Qwen => {
            ids.push(tokenizer.bos_id());
            ids.extend(tokenizer.encode("assistant\n"));
        }
    }
    Ok(ids)
}

/// Shared token and context bounds used when constructing training batches.
#[derive(Clone, Copy, Debug)]
pub struct BatchLayout {
    /// Valid padding token; never contributes a loss target.
    pub pad: u16,
    /// Number of vocabulary entries, including control tokens.
    pub vocab: usize,
    /// Maximum number of next-token prediction positions.
    pub context: usize,
}
/// Right-padded independent sequences. Prompt inputs remain visible to the
/// decoder while prompt/padding labels never enter an objective.
#[derive(Clone, Debug)]
pub struct ResponseBatch {
    pub(super) input: ForwardInput,
    pub(super) targets: Tensor<2, Int>,
    pub(super) mask: Tensor<2, Bool>,
    pub(super) valid: u64,
}

impl ResponseBatch {
    /// Construct a checked batch. `max_context` is the minimum context of
    /// every model that will consume the batch. Padding never becomes a target.
    pub fn new(
        examples: &[ResponseExample],
        layout: BatchLayout,
        device: &Device,
    ) -> Result<Self, PosttrainError> {
        let BatchLayout {
            pad,
            vocab,
            context,
        } = layout;
        let b = examples.len();
        let t = examples
            .iter()
            .map(|item| item.tokens.len() - 1)
            .max()
            .ok_or(PosttrainError::Data("empty response batch"))?;
        let n = b
            .checked_mul(t)
            .ok_or(PosttrainError::Data("batch shape overflow"))?;
        let attention_len = n
            .checked_mul(t)
            .ok_or(PosttrainError::Data("attention shape overflow"))?;
        if t > context || t > i32::MAX as usize || usize::from(pad) >= vocab {
            return Err(PosttrainError::Data(
                "batch exceeds model context or vocabulary",
            ));
        }
        let mut inputs = vec![i32::from(pad); n];
        let mut targets = vec![i32::from(pad); n];
        let mut mask = vec![false; n];
        let mut attention = vec![false; attention_len];
        let mut valid = 0;
        for (i, example) in examples.iter().enumerate() {
            if example.tokens.iter().any(|&id| usize::from(id) >= vocab) {
                return Err(PosttrainError::Data(
                    "response contains an out-of-vocabulary token",
                ));
            }
            let len = example.tokens.len() - 1;
            let base = i * t;
            for j in 0..len {
                inputs[base + j] = i32::from(example.tokens[j]);
                targets[base + j] = i32::from(example.tokens[j + 1]);
            }
            mask[base + example.prompt_len - 1..base + len].fill(true);
            valid += (example.tokens.len() - example.prompt_len) as u64;
            // Every query (including a pad query) has a real key at index 0.
            // This avoids all-masked softmax rows; pad outputs are excluded.
            for row in attention[i * t * t..(i + 1) * t * t].chunks_exact_mut(t) {
                row[..len].fill(true);
            }
        }
        let positions = (0..b).flat_map(|_| 0..t as i32).collect::<Vec<_>>();
        Ok(Self {
            input: ForwardInput {
                token_ids: Tensor::from_data(TensorData::new(inputs, [b, t]), device),
                position_ids: Tensor::from_data(TensorData::new(positions, [b, t]), device),
                attention_mask: Tensor::from_data(TensorData::new(attention, [b, 1, t, t]), device),
                loop_count: None,
            },
            targets: Tensor::from_data(TensorData::new(targets, [b, t]), device),
            mask: Tensor::from_data(TensorData::new(mask, [b, t]), device),
            valid,
        })
    }

    /// Selected next-token target count, including assistant terminators.
    #[must_use]
    pub const fn target_count(&self) -> u64 {
        self.valid
    }

    /// The shifted `[batch, position]` mask for loss or diagnostics.
    #[must_use]
    pub fn loss_mask(&self) -> &Tensor<2, Bool> {
        &self.mask
    }

    pub(super) fn forward_on(&self, device: &Device, loops: Option<u32>) -> ForwardInput {
        ForwardInput {
            token_ids: self.input.token_ids.clone().to_device(device),
            position_ids: self.input.position_ids.clone().to_device(device),
            attention_mask: self.input.attention_mask.clone().to_device(device),
            loop_count: loops,
        }
    }
}

/// Pairwise training batch. Each chosen/rejected row has an identical prompt
/// and a genuinely different response after encoding.
#[derive(Clone, Debug)]
pub struct PreferenceBatch {
    pub(super) chosen: ResponseBatch,
    pub(super) rejected: ResponseBatch,
}

impl PreferenceBatch {
    /// Chosen responses on the same mask used by the preference objective.
    #[must_use]
    pub const fn chosen(&self) -> &ResponseBatch {
        &self.chosen
    }

    /// Check pair alignment before moving the two batches to the device.
    pub fn new(
        chosen: &[ResponseExample],
        rejected: &[ResponseExample],
        layout: BatchLayout,
        device: &Device,
    ) -> Result<Self, PosttrainError> {
        if chosen.len() != rejected.len()
            || chosen
                .iter()
                .zip(rejected)
                .any(|(a, b)| a.prompt() != b.prompt() || a.response() == b.response())
        {
            return Err(PosttrainError::Data(
                "preference pairs require equal prompts and distinct responses",
            ));
        }
        Ok(Self {
            chosen: ResponseBatch::new(chosen, layout, device)?,
            rejected: ResponseBatch::new(rejected, layout, device)?,
        })
    }
}
