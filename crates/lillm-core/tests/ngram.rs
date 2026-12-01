//! Public A31 configuration, deterministic hashing and size contracts.
#![allow(clippy::unwrap_used)]

use burn::prelude::Device;
use lillm_core::{
    config::{ConfigError, ModelConfig},
    model::{InitConfig, Model},
    ngram::{NgramDiagnostics, NgramDiagnosticsError, fnv1a64_bucket},
    registry::{
        OptimGroup, ParamKind, count_trainable_parameters, count_unique_parameters, ngram_cost,
        parameter_layout, training_flops,
    },
};

const DENSE: &str = "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n";
const ENABLED: &str = "ngram_memory=\"hashed\"\n";

#[test]
fn ngram_hash_matches_independent_fixed_width_vectors() {
    // Independently calculated using little-endian struct packing and arbitrary
    // precision arithmetic reduced modulo 2^64 at each byte.
    let cases: &[(u64, &[u32], u32, u32)] = &[
        (0, &[257, 5], 4096, 3499),
        (0, &[257, 5, 0], 4096, 798),
        (0x0123_4567_89ab_cdef, &[0x0102_0304, 0xa0b0_c0d0], 97, 53),
        (
            0xfedc_ba98_7654_3210,
            &[0, 0xdead_beef, 0xffff_ffff],
            2_147_483_647,
            2_005_040_144,
        ),
    ];
    for &(seed, tokens, buckets, expected) in cases {
        assert_eq!(
            fnv1a64_bucket(seed, tokens, buckets),
            Some(expected),
            "seed={seed}, tokens={tokens:?}, buckets={buckets}",
        );
    }
}

#[test]
fn ngram_config_preserves_old_digest_and_validates_native_contract() {
    let off = ModelConfig::from_toml_str(&format!("{DENSE}ngram_memory=\"off\"")).unwrap();
    assert_eq!(
        off.digest(),
        "40e3dfcffdc6ee8e27b361ae5826c99df37400e7c289fbac337c7265b2666dc4",
        "disabled memory must not change existing checkpoint identities",
    );
    let defaults = ModelConfig::from_toml_str(&format!("{DENSE}{ENABLED}")).unwrap();
    let materialised = serde_json::to_value(&defaults).unwrap();
    assert_eq!(
        materialised["ngram"],
        serde_json::json!({"orders":[2,3], "buckets":[4096,4096], "width":64,
            "seed":0, "hash_version":1, "hash_algorithm":"fnv1a64", "injection":"input",
            "injection_version":1}),
        "canonical hashed memory pins every lookup and injection setting",
    );
    assert_eq!(
        ModelConfig::from_toml_str(&defaults.to_toml_string().unwrap()).unwrap(),
        defaults,
        "canonical TOML round trip",
    );
    assert_ne!(
        defaults.digest(),
        off.digest(),
        "hashed memory has a distinct identity"
    );
    for (text, field) in [
        (format!("{DENSE}[ngram]\nwidth=2"), "ngram"),
        (
            format!("{DENSE}{ENABLED}[ngram]\norders=[2,2]"),
            "ngram.orders",
        ),
        (
            format!("{DENSE}{ENABLED}[ngram]\nbuckets=[5]"),
            "ngram.buckets",
        ),
        (format!("{DENSE}{ENABLED}[ngram]\nwidth=0"), "ngram.width"),
        (
            format!("{DENSE}{ENABLED}[ngram]\nhash_version=2"),
            "ngram.hash_version",
        ),
        (
            format!("{DENSE}{ENABLED}[ngram]\ninjection_version=2"),
            "ngram.injection_version",
        ),
        (
            DENSE.replace("dense", "qwen-compatible") + ENABLED,
            "ngram_memory",
        ),
    ] {
        assert!(
            matches!(ModelConfig::from_toml_str(&text), Err(ConfigError::Invalid { path, .. }) if path == field),
            "invalid hashed memory field must be rejected: {field}",
        );
    }
}

#[test]
fn ngram_parameter_cost_counts_reserved_rows_and_only_one_projection() {
    let base_text = format!("{DENSE}residual=\"gated_branches\"\nbranches=2\n");
    let base = ModelConfig::from_toml_str(&base_text).unwrap();
    let cfg = ModelConfig::from_toml_str(&format!(
        "{base_text}{ENABLED}[ngram]\nbuckets=[5,7]\nwidth=3"
    ))
    .unwrap();
    let stored = count_unique_parameters(&cfg).unwrap().get();
    let base_count = count_unique_parameters(&base).unwrap().get();
    assert_eq!(
        stored - base_count,
        330,
        "two tables plus one width-48 projection"
    );
    assert_eq!(
        count_trainable_parameters(&cfg).unwrap().get() - base_count,
        324,
        "three zero-row elements are excluded from each table",
    );
    let cost = ngram_cost(&cfg).unwrap().unwrap();
    assert_eq!(cost.table_parameters.get(), 42, "full dense tables");
    assert_eq!(cost.reserved_parameters.get(), 6, "two reserved rows");
    assert_eq!(
        cost.projection_parameters.get(),
        288,
        "the projection is shared across branches"
    );
    assert_eq!(cost.weight_bytes_fp32, 1320, "full loaded weights");
    assert_eq!(
        cost.adamw_table_state_bytes_fp32, 336,
        "two dense table moments"
    );
    assert_eq!(
        cost.adamw_state_bytes_fp32, 2640,
        "two dense moments per weight"
    );
    assert_eq!(
        cost.hybrid_state_bytes_fp32, 1488,
        "one fewer projection moment"
    );
    assert_eq!(
        cost.embedding_read_bytes_fp32_per_token, 24,
        "two three-element row gathers"
    );

    let layout = parameter_layout(&cfg).unwrap();
    let live = Model::new(&cfg, &InitConfig::default(), &Device::flex())
        .unwrap()
        .parameter_paths();
    for (name, shape, kind, group) in [
        (
            "ngram.bigram",
            [6, 3],
            ParamKind::NgramTable,
            OptimGroup::AdamW,
        ),
        (
            "ngram.trigram",
            [8, 3],
            ParamKind::NgramTable,
            OptimGroup::AdamW,
        ),
        (
            "ngram.projection",
            [48, 6],
            ParamKind::NgramProjection,
            OptimGroup::Muon,
        ),
    ] {
        let spec = layout.iter().find(|p| p.name == name).unwrap();
        let param = live.iter().find(|p| p.path == name).unwrap();
        assert_eq!(spec.shape, shape, "registered shape of {name}");
        assert_eq!(param.shape, shape, "live shape of {name}");
        assert_eq!(
            (spec.kind, spec.optimizer_group),
            (kind, group),
            "optimiser policy for {name}"
        );
    }
    for depth in [1, 7] {
        let (matmul, attention) = training_flops(&cfg, 20, 10, depth);
        let (base_matmul, base_attention) = training_flops(&base, 20, 10, depth);
        assert_eq!(
            matmul - base_matmul,
            34_560.0,
            "one projection per slot at depth {depth}"
        );
        assert_eq!(
            attention, base_attention,
            "lookup does not change attention work"
        );
    }
}

#[test]
fn ngram_collision_sample_counts_distinct_keys_not_repeats() {
    let cfg =
        ModelConfig::from_toml_str(&format!("{DENSE}{ENABLED}[ngram]\nbuckets=[1,1]")).unwrap();
    let mut observer = NgramDiagnostics::new(&cfg).unwrap();
    let tokens = [257, 4, 4, 4, 17, 4, 256, 4, 257, 4, 4, 4];
    let positions = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let segments = [0, 0, 0, 0, 1, 1, -1, 1, 1, 1, 1, 1];
    assert_eq!(
        observer.observe(&[257, -1], &[0, 1], &[0, 0], [1, 2]),
        Err(NgramDiagnosticsError::Index),
        "rejected metadata must not consume any sample slots",
    );
    observer
        .observe(&tokens, &positions, &segments, [1, 12])
        .unwrap();
    let report = observer.finish();
    assert_eq!(
        report.sampled_positions, 12,
        "all input slots, including padding"
    );
    for (stats, (order, valid, masked, distinct, collisions)) in
        report.orders.iter().zip([(2, 7, 5, 3, 2), (3, 4, 8, 2, 1)])
    {
        assert_eq!(stats.order, order, "concatenation order");
        assert_eq!(
            stats.valid_hits, valid,
            "valid occurrences at order {order}"
        );
        assert_eq!(
            stats.masked_hits, masked,
            "unavailable occurrences at order {order}"
        );
        assert_eq!(
            stats.distinct_ngrams, distinct,
            "exact keys at order {order}"
        );
        assert_eq!(
            stats.collision_keys, collisions,
            "distinct collisions at order {order}"
        );
        assert_eq!(stats.occupied_buckets, 1, "only one usable bucket");
        assert_eq!(
            stats.bucket_hits,
            [(1, valid)],
            "sparse hit count at order {order}"
        );
    }
}

#[test]
fn ngram_collision_sample_is_bounded_across_rows_and_observations() {
    let cfg = ModelConfig::from_toml_str(&format!("{DENSE}{ENABLED}[ngram]\norders=[3]")).unwrap();
    let mut observer = NgramDiagnostics::new(&cfg).unwrap();
    observer
        .observe(&[4, 5, 6, 7], &[9, 10, 11, 12], &[0; 4], [2, 2])
        .unwrap();
    let n: usize = 4100;
    let tokens = vec![8; n];
    let positions: Vec<_> = (13..13 + n as i32).collect();
    observer
        .observe(&tokens, &positions, &vec![0; n], [1, n])
        .unwrap();
    observer.observe(&[9], &[0], &[0], [1, 1]).unwrap();
    let report = observer.finish();
    assert_eq!(report.sampled_positions, 4096, "fixed bound across calls");
    assert_eq!(
        report.orders[0].masked_hits, 6,
        "two short rows and no carry into the next call"
    );
    assert_eq!(
        report.orders[0].distinct_ngrams, 1,
        "unsampled rows add no keys"
    );
}
