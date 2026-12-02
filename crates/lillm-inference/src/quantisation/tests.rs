#![allow(clippy::expect_used)]

use approx::assert_abs_diff_eq;
use burn::prelude::Device;
use lillm_core::{
    config::ModelConfig,
    model::{InitConfig, Model},
    units::OptimizerStep,
};
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile, SpecialToken};

use super::*;
use crate::bundle::{self, ExportError, Prefix, VerifiedBundle};

#[test]
fn signed_nibbles_are_low_first_with_zero_tail() -> Result<(), QuantisationError> {
    let packed = PackedWeights::pack([1, 5], &[-7.0, 7.0, -3.4, 3.4, 0.6], Precision::Int4)?;
    assert_eq!(
        packed.codes(),
        &[0x79, 0x3d, 0x01],
        "two's complement, low nibble first"
    );
    assert_eq!(
        packed.unpack(),
        [-7.0, 7.0, -3.0, 3.0, 1.0],
        "independent signed reference"
    );
    assert_eq!(
        PackedWeights::from_codes([1, 1], Precision::Int4, 1.0, vec![0x71]),
        Err(QuantisationError::Encoding),
        "odd tail must be zero"
    );
    assert_eq!(
        PackedWeights::from_codes([1, 1], Precision::Int4, 1.0, vec![0x08]),
        Err(QuantisationError::Encoding),
        "INT4 minimum is reserved"
    );
    assert_eq!(
        PackedWeights::from_codes([1, 1], Precision::Int8, 1.0, vec![0x80]),
        Err(QuantisationError::Encoding),
        "INT8 minimum is reserved"
    );
    Ok(())
}

#[test]
fn subnormals_extremes_zeros_and_scale_validation() -> Result<(), QuantisationError> {
    for precision in [Precision::Int4, Precision::Int8] {
        let epsilon = f32::from_bits(1);
        let small = PackedWeights::pack([1, 2], &[-epsilon, epsilon], precision)?;
        assert_eq!(
            small.unpack(),
            [-epsilon, epsilon],
            "do not round scale into FP32 zero"
        );
        let max = PackedWeights::pack([1, 2], &[-f32::MAX, f32::MAX], precision)?;
        assert_eq!(
            max.unpack(),
            [-f32::MAX, f32::MAX],
            "extremes remain finite"
        );
        assert_eq!(
            PackedWeights::pack([1, 2], &[0.0, -0.0], precision)?.unpack(),
            [0.0, 0.0],
            "zero matrix"
        );
        assert_eq!(
            PackedWeights::from_codes([1, 1], precision, f64::INFINITY, vec![1]),
            Err(QuantisationError::Encoding),
            "non-finite scales reject"
        );
        assert_eq!(
            PackedWeights::from_codes([1, 1], precision, f64::MAX, vec![1]),
            Err(QuantisationError::Encoding),
            "scales outside FP32 representability reject"
        );
    }
    assert_eq!(
        PackedWeights::pack([1, 2], &[0.0], Precision::Int8),
        Err(QuantisationError::Shape),
        "shape controls required input length"
    );
    assert_eq!(
        PackedWeights::pack([1, 1], &[f32::NAN], Precision::Int8),
        Err(QuantisationError::Nonfinite(0)),
        "NaN does not calibrate"
    );
    Ok(())
}

#[test]
fn octet_storage_and_quantisation_error_match_independent_reference()
-> Result<(), QuantisationError> {
    let input = [-12.0, 3.5, 1.0, -0.01, 0.0, 12.0];
    let packed = PackedWeights::pack([2, 3], &input, Precision::Int8)?;
    assert_eq!(
        packed.codes(),
        &[129, 37, 11, 0, 0, 127],
        "known symmetric signed octet codes"
    );
    let expected = [-12.0, 444.0 / 127.0, 132.0 / 127.0, 0.0, 0.0, 12.0];
    for (restored, expected) in packed.unpack().into_iter().zip(expected) {
        assert_abs_diff_eq!(restored, expected, epsilon = f32::EPSILON);
    }
    Ok(())
}

#[test]
fn cpu_packed_files_restore_and_score_identical_held_out_targets() -> Result<(), ExportError> {
    let dir = tempfile::tempdir().expect("temporary export root");
    let tokenizer = BpeTokenizer::train(
        &["An original training phrase."],
        263,
        PretokenizerProfile::LillmDefault,
    )?;
    let cfg = ModelConfig::from_toml_str(
        "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n[shape]\nvocab_size=263",
    )?;
    let device = Device::flex();
    let model = Model::new(&cfg, &InitConfig::default(), &device)?;
    // Weight snapshots come from a deterministic random fixture. This test
    // measures restore and held-out metric wiring, not language quality.
    let text = "Held-out line.";
    let mut tokens = vec![SpecialToken::Bos.id()];
    tokens.extend(tokenizer.encode(text));
    tokens.push(SpecialToken::Eos.id());
    let bundle_path = dir.path().join("bundle");
    bundle::publish(
        &bundle_path,
        &model,
        &tokenizer,
        bundle::Provenance {
            checkpoint_sha256: "1".repeat(64),
            step: OptimizerStep::new(0),
            metrics_sha256: None,
            weight_average: None,
            licence: "Apache-2.0 fixture".into(),
        },
        &bundle::GenerationConfig {
            max_new_tokens: 4,
            loop_count: None,
        },
        &[Prefix::unpadded(&tokens)?],
    )?;
    let verified = VerifiedBundle::open(&bundle_path)?;
    let int4_path = dir.path().join("int4");
    let int8_path = dir.path().join("int8");
    let int4 = publish(
        &int4_path,
        &verified,
        Precision::Int4,
        std::slice::from_ref(&tokens),
        None,
    )?;
    let int8 = publish(
        &int8_path,
        &verified,
        Precision::Int8,
        std::slice::from_ref(&tokens),
        None,
    )?;
    assert!(
        int4.weights_bytes < int8.weights_bytes && int8.weights_bytes < int8.source_weights_bytes,
        "compare actual on-disk containers"
    );
    for report in [&int4, &int8] {
        assert_eq!(
            report.baseline.text_bytes,
            text.len() as u64,
            "BOS/EOS add no text bytes"
        );
        assert_eq!(
            report.quantised.tokens.get(),
            tokens.len() as u64 - 1,
            "evaluate EOS but not BOS"
        );
        assert_abs_diff_eq!(
            report.quantised.bits_per_byte,
            report.quantised.nll / (text.len() as f64 * 2.0_f64.ln()),
            epsilon = 1e-12
        );
        assert!(
            (report.quantised.cross_entropy - report.baseline.cross_entropy).abs() < 0.1,
            "bounded distortion for this fixture"
        );
    }
    let restored = QuantisedModel::open(&int4_path, &verified)?.load_model(&device)?;
    let probe = Prefix::unpadded(&tokens[..2])?;
    let baseline_scores = probe.native(&model, &device, None)?;
    let packed_scores = probe.native(&restored, &device, None)?;
    assert!(
        baseline_scores
            .iter()
            .zip(packed_scores)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "loader must use packed data, not return the source model"
    );
    std::fs::write(int4_path.join("packed.safetensors"), b"corrupt")
        .expect("replace a local fixture file");
    assert!(
        QuantisedModel::open(&int4_path, &verified).is_err(),
        "digest detects corrupt packed payload"
    );
    Ok(())
}
