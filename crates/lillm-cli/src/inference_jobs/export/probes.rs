use lillm_data::dataset::{Corpus, Split};
use lillm_data::tokenizer::{BpeTokenizer, SpecialToken};
use lillm_inference::bundle::Prefix;
use lillm_inference::gguf::Probe;
use lillm_train::config::Sha256Digest;
use lillm_train::worker::WorkerError;
use serde::{Deserialize, Serialize};

use super::super::{JobResult, invalid};

pub(super) fn prefixes(context: usize) -> JobResult<[Prefix; 2]> {
    let t = context.min(4);
    // T=1, and B=2 with a fully masked first query, a partly masked row,
    // and rotary positions not encoded in token IDs. T>1 whenever legal.
    let mut valid = vec![true; 2 * t];
    valid[t] = false;
    if t > 1 {
        valid[t - 1] = false;
    }
    Ok([
        Prefix::unpadded(&[b'A'.into()])?,
        Prefix::new(
            2,
            t,
            (32..32 + 2 * t as i64).collect(),
            (0..t as i64).chain((0..t as i64).rev()).collect(),
            valid,
        )?,
    ])
}

pub(super) fn gguf_prompt(tokenizer: &BpeTokenizer, context: usize) -> JobResult<&'static str> {
    for prompt in [" A small fox says hello!", " A!", "a!", "a?"] {
        let n = tokenizer.try_encode(prompt)?.len();
        if (2..=context.min(32)).contains(&n) {
            return Ok(prompt);
        }
    }
    Err(super::unsupported("GGUF needs room for at least two literal validation tokens").into())
}

pub(super) fn gguf_inputs(scored: &str) -> [Probe<'_>; 4] {
    let special = "<|im_start|>user\nHi!<|im_end|>";
    [
        Probe {
            text: scored,
            parse_special: false,
            score: true,
        },
        Probe {
            text: "  café, 中文; 🦊! १२३\n",
            parse_special: false,
            score: false,
        },
        Probe {
            text: special,
            parse_special: true,
            score: false,
        },
        Probe {
            text: special,
            parse_special: false,
            score: false,
        },
    ]
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Selection {
    split: Split,
    dataset_id: String,
    split_sha256: String,
    policy: String,
    documents: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    id: String,
    document_sha256: Sha256Digest,
    prefix_sha256: Sha256Digest,
    bytes: usize,
    targets: usize,
}

pub(super) struct Holdout {
    pub tokens: Vec<Vec<u16>>,
    pub selection: Selection,
}

pub(super) fn held_out(
    corpus: &Corpus,
    tokenizer: &BpeTokenizer,
    context: usize,
    mut check: impl FnMut() -> Result<(), WorkerError>,
) -> JobResult<Holdout> {
    let manifest = corpus.manifest();
    let mut selection = Selection {
        split: Split::Test,
        dataset_id: manifest.dataset_id.clone(),
        split_sha256: manifest.splits[Split::Test as usize]
            .documents_sha256
            .clone(),
        policy: "first_four_test_documents_utf8_prefix_up_to_64_bytes_no_eos".into(),
        documents: Vec::new(),
    };
    let mut tokens = Vec::new();
    let bytes = context.min(64);
    for document in corpus.documents(Split::Test)?.take(4) {
        check()?;
        let document = document?;
        let text = &document.text[..document.text.floor_char_boundary(bytes)];
        if text.is_empty() {
            continue;
        }
        // Prepend BOS to predict the first raw byte/token. Do not synthesise
        // EOS at the truncated boundary or charge control tokens to BPB.
        let mut ids = vec![SpecialToken::Bos.id()];
        ids.extend(tokenizer.try_encode(text)?);
        selection.documents.push(Sample {
            id: document.id,
            document_sha256: document.sha256.into(),
            prefix_sha256: Sha256Digest::of(text.as_bytes()),
            bytes: text.len(),
            targets: ids.len() - 1,
        });
        tokens.push(ids);
    }
    if tokens.is_empty() {
        return Err(invalid("no nonempty frozen test prefix fits the checkpoint context").into());
    }
    Ok(Holdout { tokens, selection })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lillm_data::dataset::import_fixture;
    use lillm_data::tokenizer::PretokenizerProfile;

    #[test]
    fn ptq_selects_frozen_test_prefixes_without_counting_a_control_token() -> JobResult {
        let home = tempfile::tempdir()?;
        let corpus = import_fixture(&home.path().join("corpus"))?;
        let tokenizer =
            BpeTokenizer::train(&["byte fixture"], 263, PretokenizerProfile::LillmDefault)?;
        let result = held_out(&corpus, &tokenizer, 17, || Ok(()))?;
        let expected = corpus
            .documents(Split::Test)?
            .take(4)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            result.tokens.len(),
            expected.len(),
            "score the bounded deterministic sample of frozen test documents",
        );
        for ((tokens, proof), document) in result
            .tokens
            .iter()
            .zip(result.selection.documents)
            .zip(expected)
        {
            assert_eq!(
                proof.id, document.id,
                "measurement must identify the frozen test document"
            );
            let prefix = tokenizer.decode(&tokens[1..], false)?;
            assert!(
                document.text.starts_with(&prefix) && (1..=17).contains(&prefix.len()),
                "score original UTF-8 bytes within the forward context bound",
            );
            assert!(
                tokens.len() <= 18
                    && tokens[0] == SpecialToken::Bos.id()
                    && tokens[1..].iter().all(|&id| !tokenizer.is_special_id(id)),
                "BOS predicts the first raw token and EOS is not scored at a truncated boundary",
            );
            assert_eq!(
                proof.bytes,
                prefix.len(),
                "BPB denominator counts only measured raw bytes"
            );
        }
        Ok(())
    }
}
