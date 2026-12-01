#![allow(clippy::unwrap_used)]

use super::*;
use crate::{
    dataset::import_fixture,
    tokenizer::{MIN_VOCAB_SIZE, PretokenizerProfile},
};

#[test]
fn response_mask_learns_first_literal_byte_and_both_terminators() {
    let model = BpeTokenizer::train(
        &["irrelevant"],
        MIN_VOCAB_SIZE,
        PretokenizerProfile::LillmDefault,
    )
    .unwrap();
    let example = encode_response(&model, "Hi", "<|bos|>", 30).unwrap();
    let first = example.loss_mask.iter().position(|&learn| learn).unwrap();
    assert_eq!(
        example.input_ids[first],
        i32::from(SpecialToken::Assistant.id()),
        "the first response label follows ASSISTANT"
    );
    let expected: Vec<_> = "<|bos|>"
        .bytes()
        .map(i32::from)
        .chain([
            i32::from(SpecialToken::Sep.id()),
            i32::from(SpecialToken::Eos.id()),
        ])
        .collect();
    assert_eq!(
        &example.target_ids[first..],
        expected.as_slice(),
        "literal controls remain bytes; terminators are supervised"
    );
    assert!(
        example.loss_mask[first..].iter().all(|&learn| learn),
        "no response labels may be dropped"
    );
    assert!(
        encode_response(&model, "Hi", "test", 8).is_err(),
        "oversize examples are never truncated"
    );
    assert!(
        encode_response(&model, "Hi", "　", 30).is_err(),
        "empty Unicode response must not train only on controls"
    );
}

#[test]
fn continuation_uses_training_documents_and_disjoint_responses() {
    let tmp = tempfile::tempdir().unwrap();
    let corpus = import_fixture(tmp.path()).unwrap();
    let training: Vec<_> = corpus
        .documents(Split::Train)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let examples: Vec<_> = story_instructions(&corpus)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        examples.len(),
        training.len(),
        "every fixture story has continuation context"
    );
    for (example, story) in examples.iter().zip(training) {
        assert_eq!(
            (&example.source_id, example.source_sha256),
            (&story.id, story.sha256),
            "provenance must point exclusively to training stories"
        );
        assert!(
            story.text.ends_with(&example.response),
            "response is the original continuation"
        );
        assert!(
            !example.prompt.contains(&example.response),
            "do not include target text in the prompt"
        );
    }
}

#[test]
fn fixture_rewards_reject_repetition_and_invalid_output() {
    let fixture = PostTrainingFixture::load().unwrap();
    let ex = fixture.examples(Split::Train).next().unwrap();
    for text in [
        "",
        "Kit Kit Kit Kit. Kit Kit home.",
        "Kit sat down. The dogs ran home.\n",
        "Kit sat down. The dogs ran � home.",
    ] {
        assert_eq!(
            ex.reward.score(text),
            StoryScore::Invalid,
            "reward must reject {text:?}"
        );
    }
    let oversized = format!("{}{}", " ".repeat(513), ex.chosen);
    assert_eq!(
        ex.reward.score(&oversized),
        StoryScore::Invalid,
        "padding cannot bypass the byte budget"
    );
    assert_eq!(
        ex.reward.score("Kitten sat down. The dogs ran home."),
        StoryScore::ConstraintMiss,
        "character substrings are not names"
    );
    assert_eq!(
        ex.reward.score(&ex.chosen),
        StoryScore::Satisfied,
        "valid original output satisfies the rubric"
    );
}
