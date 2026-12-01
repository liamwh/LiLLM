#![allow(clippy::expect_used)]

use super::*;

use lillm_core::config::ModelConfig;
use lillm_core::model::InitConfig;
use lillm_data::tokenizer::PretokenizerProfile;

fn settings(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        report_candidates: 3,
        loop_count: None,
        prefix: PrefixMode::Full,
        sampling: SamplingConfig::default(),
    }
}

fn byte_tokenizer() -> BpeTokenizer {
    BpeTokenizer::train(&["fixture"], 263, PretokenizerProfile::LillmDefault)
        .expect("train byte vocabulary")
}

fn scripted(
    ids: &[u16],
    context: usize,
    max_new_tokens: usize,
) -> (GenerationSummary, String, usize) {
    let mut ids = ids.iter().copied();
    let config = settings(max_new_tokens);
    let mut sampler = Sampler::new(config.sampling).expect("valid config");
    let mut text = String::new();
    let mut calls = 0;
    let summary = decode(
        &[SpecialToken::Bos.id()],
        context,
        config,
        Instant::now(),
        &mut sampler,
        &byte_tokenizer(),
        |_| {
            calls += 1;
            Ok(ids.next().map(|id| {
                let mut logits = vec![f32::NEG_INFINITY; 263];
                logits[usize::from(id)] = 0.0;
                logits[usize::from(SpecialToken::Assistant.id())] = 100.0;
                logits
            }))
        },
        |event| {
            match event {
                GenerationEvent::Token { text: part, .. } | GenerationEvent::Flush(part) => {
                    text.push_str(part)
                }
            }
            Ok(())
        },
    )
    .expect("scripted completion");
    (summary, text, calls)
}

#[test]
fn split_unicode_stream_finishes_at_eos_without_role_text() {
    let (result, text, calls) = scripted(
        &[0xe2, 0x82, 0xac, SpecialToken::Eos.id(), b'x'.into()],
        9,
        8,
    );
    assert_eq!(text, "€", "split code point and control-token exclusion");
    assert_eq!(
        result.stop,
        StopReason::EndToken,
        "EOS should stop before later scores"
    );
    assert_eq!(
        result.token_ids,
        [0xe2, 0x82, 0xac, SpecialToken::Eos.id()],
        "EOS exists in token trace"
    );
    assert_eq!(calls, 4, "never evaluate after EOS");
}

#[test]
fn context_token_limit_and_cancellation_stop_without_extra_forward() {
    let (context, text, calls) = scripted(&[b'a'.into(), b'b'.into()], 2, 3);
    assert_eq!(
        (context.stop, text.as_str(), calls),
        (StopReason::ContextLimit, "a", 1),
        "context bound"
    );
    let (limit, text, calls) = scripted(&[0xe2, b'x'.into()], 9, 1);
    assert_eq!(
        (limit.stop, text.as_str(), calls),
        (StopReason::TokenLimit, "�", 1),
        "flush an incomplete code point only on normal stop"
    );
    let (cancel, text, calls) = scripted(&[0xe2], 9, 3);
    assert_eq!(
        (cancel.stop, text.as_str(), calls),
        (StopReason::Cancelled, "", 2),
        "cancelled stream must not emit a replacement for work that was stopped"
    );
}

#[test]
fn cached_generation_matches_reference_prefill_after_depth_change() {
    let cfg = ModelConfig::from_toml_str(
        "schema_version=1\nfamily=\"loop\"\nprofile=\"micro\"\n[shape]\nvocab_size=263\n[loop]\nprelude_layers=1\ncore_layers=2\ncoda_layers=1\nmax_inference_loops=4\ntrain_loops=3\ninjection=\"reinject\"\ninjection_alpha=0.13",
    ).expect("valid recurrent fixture");
    let device = Device::flex();
    let model = Model::new(&cfg, &InitConfig::default(), &device).expect("initialised model");
    let tokenizer = byte_tokenizer();
    let generator = Generator {
        model: &model,
        tokenizer: &tokenizer,
        device: &device,
        model_digest: "model",
        tokenizer_digest: "tokenizer",
    };
    let prompt = generator.continuation_prompt("Once");
    for loops in [1, 3, 4] {
        let mut config = settings(3);
        config.loop_count = Some(loops);
        let record = |config| {
            let mut selected = Vec::new();
            let summary = generator
                .generate(
                    &prompt,
                    config,
                    || false,
                    |event| {
                        if let GenerationEvent::Token {
                            selected: token, ..
                        } = event
                        {
                            selected.push(token);
                        }
                        Ok(())
                    },
                )
                .expect("CPU generation");
            (summary, selected)
        };
        let (reference, ref_scores) = record(config);
        config.prefix = PrefixMode::Cached {
            max_cache_bytes: 4096 * 1024,
        };
        let (cached, cached_scores) = record(config);
        assert_eq!(
            cached.token_ids, reference.token_ids,
            "identical greedy sequence at R={loops}"
        );
        assert_eq!(cached.stop, reference.stop, "identical stop at R={loops}");
        assert!(cached.cache_bytes > 0, "cached path stored histories");
        for (c, r) in cached_scores.iter().zip(&ref_scores) {
            assert!(
                (c.logit - r.logit).abs() <= 1e-5 + 1e-4 * r.logit.abs(),
                "logit mismatch at R={loops}: {c:?} vs {r:?}"
            );
        }
        config.prefix = PrefixMode::Cached { max_cache_bytes: 0 };
        assert!(
            matches!(
                generator.generate(&prompt, config, || false, |_| Ok(())),
                Err(GenerationError::CacheLimit(0))
            ),
            "cache limit cannot switch computation mode"
        );
    }
    let mut config = settings(3);
    config.loop_count = Some(5);
    assert!(
        matches!(
            generator.generate(&prompt, config, || false, |_| Ok(())),
            Err(GenerationError::Depth)
        ),
        "depth beyond the declared bound is rejected"
    );
    config.loop_count = Some(3);
    let stop = generator
        .generate(
            &prompt,
            config,
            || true,
            |_| Err(io::Error::other("cancel emitted text")),
        )
        .expect("cancel before the first forward");
    assert_eq!(stop.stop, StopReason::Cancelled, "cancelled before prefill");
}

#[test]
fn ngram_cancelled_prefill_never_emits_and_new_session_replays() {
    let cfg = ModelConfig::from_toml_str(
        "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\nngram_memory=\"hashed\"\
         \n[shape]\nvocab_size=263\nn_layers=1\ncontext_length=4\
         \n[ngram]\nbuckets=[7,11]\nwidth=3",
    )
    .expect("valid hashed fixture");
    let device = Device::flex();
    let model = Model::new(&cfg, &InitConfig::default(), &device).expect("initialised model");
    let tokenizer = byte_tokenizer();
    let generator = Generator {
        model: &model,
        tokenizer: &tokenizer,
        device: &device,
        model_digest: "model",
        tokenizer_digest: "tokenizer",
    };
    let prompt = generator.continuation_prompt("ab");
    let reference = settings(2);
    let mut cached = reference;
    cached.prefix = PrefixMode::Cached {
        max_cache_bytes: 4096,
    };
    let mut checks = 0;
    let stopped = generator
        .generate(
            &prompt,
            cached,
            || {
                checks += 1;
                checks == 2
            },
            |_| Err(io::Error::other("cancelled prefill emitted a token")),
        )
        .expect("post-forward cancellation is a normal stop");
    assert_eq!(
        checks, 2,
        "cancellation is checked on both sides of prefill"
    );
    assert_eq!(
        stopped.stop,
        StopReason::Cancelled,
        "no token sampled after cancellation"
    );
    assert!(
        stopped.token_ids.is_empty(),
        "cancelled prefill published nothing"
    );
    let shape = cfg.shape();
    let kv_only = prompt.len() * shape.n_kv_heads * shape.d_head * 2 * DType::F32.size();
    assert!(
        stopped.cache_bytes > kv_only,
        "reported resident size includes the n-gram tail"
    );

    let replay = |config| {
        generator
            .generate(&prompt, config, || false, |_| Ok(()))
            .expect("fresh session after cancellation")
    };
    let full = replay(reference);
    let fresh = replay(cached);
    assert_eq!(
        fresh.token_ids, full.token_ids,
        "fresh cache prefills from the supplied prompt"
    );
    assert_eq!(
        fresh.stop, full.stop,
        "cached and uncached sessions respect the same context"
    );

    cached.prefix = PrefixMode::Cached {
        max_cache_bytes: kv_only,
    };
    assert!(
        matches!(
            generator.generate(&prompt, cached, || false, |_| Ok(())),
            Err(GenerationError::CacheLimit(bytes)) if bytes == kv_only
        ),
        "a budget for only KV cannot fit the affected cache",
    );
}
