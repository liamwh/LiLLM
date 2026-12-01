#![allow(clippy::unwrap_used, clippy::expect_used)]

use proptest::prelude::*;
use proptest::test_runner::{RngAlgorithm, RngSeed};
use tokenizers::Tokenizer;

use super::{BpeTokenizer, PretokenizerProfile, SpecialTokenPolicy};

fn tricky_strings() -> Vec<String> {
    [
        "",
        "Hello, world!",
        "Hello world",
        "Hello  world",
        "  leading and trailing  ",
        "tabs\there\t\tand\tnewlines\n\n\r\nCRLF\r\n",
        "naïve café résumé façade",
        "Grüße München",
        "日本語のテキスト",
        "中文测试",
        "한국어",
        "Привет мир",
        "Ελληνικά",
        "עברית",
        "العربية",
        "👨‍👩‍👧‍👦 family 👩‍💻 coder 🏳️‍🌈 flag ❤️ heart 👍🏽 🇯🇵",
        "cafe\u{301} A\u{30A}\u{301} नमस्ते ภาษาไทย 각",
        "a    b",
        "a\n\n\n\nb",
        "   ",
        "\n",
        "\t \t",
        "a\u{00A0}b",
        "a\u{3000}b",
        "a\u{200B}b",
        "\u{FEFF}abc",
        "line1\r\nline2\r\n",
        "a\r\nb",
        "a\rb",
        "!!!???...—–«»“”‘’\"'",
        "don't it's we're I've you'll they'd I'm",
        "DON'T IT'S WE'RE",
        "'s 't 're 've 'm 'll 'd 'S 'T 'RE",
        "1234567890 3.14159 1,000,000 Ⅻ ½ ²",
        "abc123def a1b2c3 42nd ٤٢ x² \u{FF11}\u{FF12}",
        "<|bos|>",
        "<|pad|><|eos|>",
        "<|user|>hi<|sep|>",
        "<|im_start|>user\nhello<|im_end|>",
        "<|endoftext|>",
        "text with <|assistant|> inside",
        "<|bos bos|> <|bos|><|bos|>",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        // "ab" repeated 100 times is appended below
        "aaaaabbbbb",
        "abcabcabc",
        "aaa",
        "aaaa",
        "aabaa",
        "ababa",
        "banana",
        "The quick brown fox jumps over the lazy dog. 0123456789 😀 — 'quoted' \"double\" <html>&amp;</html> https://example.com/path?q=1&r=2#frag user@example.com",
        "3.141592653589793238462643383279",
        "\u{2028}\u{2029}\u{0085}",
        "\u{180E}x\u{00AD}y",
        "\0\x01\x02\x1f\x7f",
        "\u{0080}\u{009F}",
        "\u{E000}\u{F8FF}\u{10FFFF}",
        "\u{10400}\u{1D400}",
        "\u{2160}\u{2183}",
    ]
    .into_iter()
    .map(str::to_owned)
    .chain(["ab".repeat(100), "a".repeat(300)])
    .collect()
}

const CORPUS: &[&str] = &[
    "Once upon a time, there was a little girl named Lucy. She loved to play outside in the sunshine.",
    "Lucy had a best friend named Tom. They liked to play hide and seek in the park.",
    "One day, Lucy and Tom found a lost puppy. They took care of it and found its home. 123 456!",
    "The puppy was so happy to be home. Lucy and Tom smiled and went back to play. naïve café 日本 😀",
];

#[test]
fn saved_vocab_matches_hugging_face_literal_and_special_encoding() {
    for profile in PretokenizerProfile::ALL {
        let tok = BpeTokenizer::train(CORPUS, 512, profile).unwrap();
        let dir = tempfile::tempdir().unwrap();
        tok.save(dir.path()).unwrap();
        let path = dir.path().join("tokenizer.json");
        let mut hf = Tokenizer::from_file(&path).unwrap();
        let manifest = std::fs::read(dir.path().join("manifest.json")).unwrap();
        let mut json = std::fs::read(path).unwrap();
        let reloaded = BpeTokenizer::from_saved_bytes(&json, &manifest).unwrap();
        assert_eq!(
            tok.merges(),
            reloaded.merges(),
            "manifest reconstructs merge ranks"
        );
        for text in tricky_strings() {
            hf.set_encode_special_tokens(true);
            let literal: Vec<_> = tok.encode(&text).into_iter().map(u32::from).collect();
            let loaded: Vec<_> = reloaded.encode(&text).into_iter().map(u32::from).collect();
            assert_eq!(
                hf.encode(text.as_str(), false).unwrap().get_ids(),
                literal,
                "{profile:?} literal {text:?}"
            );
            assert_eq!(loaded, literal, "{profile:?} persisted {text:?}");
            hf.set_encode_special_tokens(false);
            let control: Vec<_> = tok
                .encode_with_specials(&text, SpecialTokenPolicy::All)
                .into_iter()
                .map(u32::from)
                .collect();
            assert_eq!(
                hf.encode(text.as_str(), false).unwrap().get_ids(),
                control,
                "{profile:?} with control IDs {text:?}"
            );
        }
        json.push(b' ');
        assert!(
            BpeTokenizer::from_saved_bytes(&json, &manifest).is_err(),
            "manifest hash binds the original bytes"
        );
    }
}

#[test]
fn merge_ties_are_resolved_by_symbol_ids_not_document_order() {
    let profile = PretokenizerProfile::LillmDefault;
    let docs = ["ababa", "cd", "cd"];
    let tok = BpeTokenizer::train(&docs, 265, profile).unwrap();
    let merges: Vec<_> = tok
        .merges()
        .iter()
        .map(|m| (m.left, m.right, m.new_id, m.count_at_merge))
        .collect();
    // ab, ba and cd all occur twice. The incremental trainer first chooses
    // (97,98); after substituting ab, cd is the only pair still seen twice.
    assert_eq!(
        merges,
        [(97, 98, 263, 2), (99, 100, 264, 2)],
        "hand-counted merge order"
    );
    assert_eq!(
        tok.encode("ababa"),
        [263, 263, 97],
        "non-overlapping left-to-right replay"
    );
    let reversed = [docs[2], docs[1], docs[0]];
    let reference = BpeTokenizer::train_reference(&reversed, 265, profile).unwrap();
    assert_eq!(
        tok.merges(),
        reference.merges(),
        "document order and training algorithm don't change merge ranks"
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, rng_algorithm: RngAlgorithm::ChaCha, rng_seed: RngSeed::Fixed(625), failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn unicode_round_trips_without_implicit_special_tokens(text in any::<String>()) {
        let tokenizer = BpeTokenizer::train(CORPUS, 290, PretokenizerProfile::Qwen2).unwrap();
        let ids = tokenizer.encode(&text);
        prop_assert!(ids.iter().all(|&id| super::SpecialToken::from_id(id).is_none()));
        prop_assert_eq!(tokenizer.decode_bytes(&ids), text.as_bytes());
    }
}
