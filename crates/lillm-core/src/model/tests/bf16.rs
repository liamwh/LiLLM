use super::*;

// Independent round-to-nearest-even for the finite fixture values. Keeping the
// high 16 bits of binary32 preserves the sign, exponent and seven fraction bits.
fn rounded(x: f64) -> f64 {
    let bits = (x as f32).to_bits();
    let bias = 0x7fff + ((bits >> 16) & 1);
    f64::from(f32::from_bits((bits + bias) & 0xffff_0000))
}

fn quantised(xs: &[f64]) -> Vec<f64> {
    xs.iter().copied().map(rounded).collect()
}

fn check_matmul_and_cast_backward(device: &Device) {
    let x_raw = [1.001, 1.0];
    let w_raw = [1.0, 3.0 / 512.0];
    let x = floats(device, &x_raw, [1, 2]).require_grad();
    let w = floats(device, &w_raw, [2, 1]).require_grad();
    let result = MatmulPrecision::Bf16Reference.matmul(x.clone(), w.clone());
    let dot: f64 = x_raw
        .iter()
        .zip(w_raw)
        .map(|(&a, b)| rounded(a) * rounded(b))
        .sum();
    assert_eq!(
        result.dtype(),
        DType::F32,
        "dot product must not narrow its output"
    );
    assert_eq!(
        read_floats(result.clone()),
        [dot],
        "rounded operands, unrounded result"
    );
    assert_ne!(dot, rounded(dot), "fixture must detect a BF16 result store");
    assert_ne!(
        dot,
        x_raw[0] + w_raw[1],
        "fixture must detect missing operand casts"
    );

    let scale = 1.001;
    let grads = result.mul_scalar(scale).sum().backward();
    for (gradient, weights) in [
        (x.grad(&grads).unwrap(), w_raw),
        (w.grad(&grads).unwrap(), x_raw),
    ] {
        // Forward widening means its backward narrows. Forward narrowing means
        // its backward widens, so the leaf receives F32, not a detached tensor.
        let want = weights.map(|v| rounded(scale * rounded(v)));
        assert_eq!(gradient.dtype(), DType::F32, "leaf gradient dtype");
        assert_eq!(read_floats(gradient), want, "cast backward at both edges");
    }

    // Probe the actual public backend operation, not a capability flag. Its
    // BF16 store loses the low bits before a result cast could see them.
    let native = x
        .detach()
        .cast(DType::BF16)
        .matmul(w.detach().cast(DType::BF16));
    assert_eq!(
        native.dtype(),
        DType::BF16,
        "pinned Burn native output limitation"
    );
    assert_eq!(
        read_floats(native.cast(DType::F32)),
        [rounded(dot)],
        "result cast cannot recover lost bits"
    );
}

fn reference_logits_bf16(cfg: &ModelConfig, weights: &Weights) -> Vec<f64> {
    let weights = &weights.0;
    let s = cfg.shape();
    let (b, t) = (2, 4);
    let (width, hq, hk, d) = (s.d_model, s.n_q_heads, s.n_kv_heads, s.d_head);
    let eps = cfg.norm().epsilon;
    let linear = |x: &[f64], w: &[f64], input| {
        reference::linear(&quantised(x), &quantised(w), input, w.len() / input).unwrap()
    };
    let emb = &weights["token_embd"];
    let mut x: Vec<_> = TOKENS
        .iter()
        .flat_map(|&id| emb[id as usize * width..][..width].iter().copied())
        .collect();
    let mask: Vec<_> = mask_values()
        .into_iter()
        .map(|allow| if allow { 0.0 } else { f64::NEG_INFINITY })
        .collect();
    for layer in 0..s.n_layers {
        let w = |name: &str| weights[&format!("blocks.{layer}.{name}")].as_slice();
        let norm = reference::rms_norm(&x, w("attn_norm"), eps).unwrap();
        let project = |heads, name, norm_name: Option<&str>| {
            let raw = linear(&norm, w(name), width);
            let mut out = Vec::with_capacity(raw.len());
            for batch in 0..b {
                for h in 0..heads {
                    for pos in 0..t {
                        let offset = ((batch * t + pos) * heads + h) * d;
                        let row = &raw[offset..offset + d];
                        if let Some(name) = norm_name {
                            let normalised = if s.attention.qk_norm {
                                reference::rms_norm(row, w(name), eps).unwrap()
                            } else {
                                row.to_vec()
                            };
                            out.extend(
                                reference::rope(
                                    &normalised,
                                    i64::from(POSITIONS[batch * t + pos]),
                                    s.attention.rope_layout,
                                    s.attention.rope_base,
                                )
                                .unwrap(),
                            );
                        } else {
                            out.extend_from_slice(row);
                        }
                    }
                }
            }
            quantised(&out)
        };
        let q = project(hq, "attn_q", Some("attn_q_norm"));
        let k = project(hk, "attn_k", Some("attn_k_norm"));
        let v = project(hk, "attn_v", None);
        let attention = reference::gqa_attention(
            &q,
            &k,
            &v,
            &mask,
            AttentionShape {
                batch: b,
                query_heads: hq,
                kv_heads: hk,
                queries: t,
                keys: t,
                head_dim: d,
            },
        )
        .unwrap();
        // The softmax itself is not rounded. Only the probabilities used as
        // operands of the second dot product have BF16 precision.
        let mut a = Vec::with_capacity(x.len());
        for batch in 0..b {
            for query in 0..t {
                for head in 0..hq {
                    let p = ((batch * hq + head) * t + query) * t;
                    let values = (batch * hk + head / (hq / hk)) * t * d;
                    for col in 0..d {
                        a.push(
                            (0..t)
                                .map(|key| {
                                    rounded(attention.probabilities[p + key])
                                        * v[values + key * d + col]
                                })
                                .sum(),
                        );
                    }
                }
            }
        }
        for (residual, update) in x.iter_mut().zip(linear(&a, w("attn_output"), width)) {
            *residual += update;
        }
        let norm = reference::rms_norm(&x, w("ffn_norm"), eps).unwrap();
        let mut active = linear(&norm, w("ffn_up"), width);
        match s.mlp.activation {
            Activation::Relu2 => active.iter_mut().for_each(|x| *x = x.max(0.0).powi(2)),
            Activation::Swiglu => {
                for (x, gate) in active.iter_mut().zip(linear(&norm, w("ffn_gate"), width)) {
                    *x *= gate / (1.0 + (-gate).exp());
                }
            }
        }
        for (residual, update) in x
            .iter_mut()
            .zip(linear(&active, w("ffn_down"), s.mlp.hidden))
        {
            *residual += update;
        }
    }
    let norm = reference::rms_norm(&x, &weights["final_norm"], eps).unwrap();
    linear(&norm, weights.get("output").unwrap_or(emb), width)
}

fn check_dense(device: &Device) {
    for (activation, tied) in [("relu2", true), ("swiglu", false)] {
        let cfg = ModelConfig::from_toml_str(&format!(
            "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\n[shape]\nn_layers=1\n[shape.attention]\nqk_norm=true\n[shape.mlp]\nactivation=\"{activation}\"\n[embeddings]\ntied={tied}"
        )).unwrap();
        let model = Model::new(&cfg, &init(17), device).unwrap();
        let out = model
            .forward_bf16_reference(basic_input(device, None))
            .unwrap();
        let want = reference_logits_bf16(&cfg, &Weights::new(&model));
        let got = read_floats(out.logits.clone());
        assert_eq!(out.logits.dtype(), DType::F32, "FP32 dense logits");
        assert_eq!(got.len(), want.len(), "fixture checks every logit");
        // FP32 versus f64 reductions may straddle a BF16 rounding boundary.
        // Use the ordinary FP32 tolerance on RMS error and bound the largest
        // isolated logit error to the contribution of a single rounded term.
        let max_error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let rms = (got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        assert!(
            max_error < 5e-4 && rms < 4e-5,
            "{activation}: max error {max_error}, RMS {rms}"
        );
        let base = model.forward(basic_input(device, None)).unwrap().logits;
        let base_error = read_floats(base)
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>();
        assert!(
            base_error > rms * rms * got.len() as f64 * 8.0,
            "oracle distinguishes rounded operands from FP32 fallback"
        );
        let vocab = cfg.shape().vocab_size;
        let targets = TARGETS.map(i64::from);
        let expected = reference::cross_entropy(&want, &targets, &LOSS_MASK, vocab).unwrap();
        let loss = loss(out.logits, device);
        assert_eq!(loss.dtype(), DType::F32, "FP32 loss");
        assert_relative_eq!(
            loss.into_scalar::<f32>() as f64,
            expected.loss,
            epsilon = 1e-4
        );
    }
}

#[test]
fn cpu_bf16_reference_matches_rounded_operand_oracles() {
    check_matmul_and_cast_backward(&Device::flex().autodiff());
    check_dense(&Device::flex());
}

#[test]
fn cpu_bf16_reference_keeps_sensitive_reductions_fp32() {
    let device = Device::flex();
    let q = [100.0, 1.0, 1.0, 0.0];
    let k = [100.0, 1.0, 100.0, 0.5];
    let v = [1.0, 0.0, 0.0, 1.0];
    let allowed = [true, true, false, false];
    let (_, probs) = attention(
        floats(&device, &q, [1, 1, 2, 2]),
        floats(&device, &k, [1, 1, 2, 2]),
        floats(&device, &v, [1, 1, 2, 2]),
        mask_tensor(&device, &allowed, [1, 1, 2, 2]),
        true,
        MatmulPrecision::Bf16Reference,
    );
    let probs = probs.unwrap();
    assert_eq!(probs.dtype(), DType::F32, "FP32 masked softmax");
    let actual = read_floats(probs);
    let expected = 1.0 / (1.0 + (-0.5 / 2.0_f64.sqrt()).exp());
    assert_relative_eq!(actual[0], expected, epsilon = 1.5e-4);
    assert_relative_eq!(actual[1], 1.0 - expected, epsilon = 1.5e-4);
    assert_eq!(&actual[2..], [0.0, 0.0], "empty attention row");

    let logits = [1000.125, 1000.0, -1000.0, f64::NAN, f64::NAN, f64::NAN];
    let out = masked_cross_entropy(
        floats(&device, &logits, [1, 2, 3]),
        token_tensor(&device, &[1, -1], [1, 2]),
        mask_tensor(&device, &[true, false], [1, 2]),
    )
    .unwrap();
    assert_eq!(out.sum_nll.dtype(), DType::F32, "FP32 masked log-sum-exp");
    assert_relative_eq!(
        out.sum_nll.into_scalar::<f32>() as f64,
        0.125_f64.exp().ln_1p(),
        epsilon = 1e-6
    );
}

#[test]
fn cpu_bf16_reference_rejects_an_unqualified_profile() {
    let device = Device::flex();
    let cfg = loop_config(false);
    let model = Model::new(&cfg, &init(17), &device).unwrap();
    assert!(
        matches!(
            model.forward_bf16_reference(basic_input(&device, Some(2))),
            Err(ModelError::Bf16ReferenceBounds)
        ),
        "loop execution must not quietly use another precision"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA execution requires the shared GPU lease and electricity accounting"]
fn cuda_bf16_reference_and_native_output_gap() {
    let device = Device::cuda(0);
    check_matmul_and_cast_backward(&device.clone().autodiff());
    check_dense(&device);
}
