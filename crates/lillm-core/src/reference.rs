//! Independent scalar f64 oracles for tests and the learning page.

use thiserror::Error;

use crate::config::RopeLayout;

/// Invalid input to a reference operation.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum ReferenceError {
    /// Slice lengths do not match the specified dimensions.
    #[error("invalid reference operation shape")]
    Shape,
    /// The normalisation epsilon or rotary base is not in its domain.
    #[error("invalid reference operation settings")]
    Settings,
    /// An unmasked target is outside the vocabulary.
    #[error("an unmasked target is outside the vocabulary")]
    Target,
    /// No target was selected for training.
    #[error("loss mask selects no targets")]
    NoValidTargets,
}

/// `gamma*x/sqrt(mean(x²)+epsilon)` for each `gamma.len()`-element row [R03, R04].
pub fn rms_norm(input: &[f64], gamma: &[f64], epsilon: f64) -> Result<Vec<f64>, ReferenceError> {
    if gamma.is_empty() || !input.len().is_multiple_of(gamma.len()) {
        return Err(ReferenceError::Shape);
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(ReferenceError::Settings);
    }
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(gamma.len()) {
        let mean_square = row.iter().map(|x| x * x).sum::<f64>() / gamma.len() as f64;
        let divisor = (mean_square + epsilon).sqrt();
        output.extend(row.iter().zip(gamma).map(|(x, scale)| x * scale / divisor));
    }
    Ok(output)
}

/// Pairwise RoPE on one row of head width `D`, with angle
/// `position * base^(-2i/D)` and the selected pair convention [R04].
pub fn rope(
    input: &[f64],
    position: i64,
    layout: RopeLayout,
    base: f64,
) -> Result<Vec<f64>, ReferenceError> {
    if input.is_empty() || !input.len().is_multiple_of(2) {
        return Err(ReferenceError::Shape);
    }
    if !base.is_finite() || base <= 1.0 || position < 0 {
        return Err(ReferenceError::Settings);
    }
    let mut out = vec![0.0; input.len()];
    let half = input.len() / 2;
    for i in 0..half {
        let angle = position as f64 * base.powf(-(i as f64) / half as f64);
        let (s, c) = angle.sin_cos();
        let (a, b) = match layout {
            RopeLayout::Adjacent => (2 * i, 2 * i + 1),
            RopeLayout::SplitHalf => (i, i + half),
        };
        out[a] = input[a] * c - input[b] * s;
        out[b] = input[a] * s + input[b] * c;
    }
    Ok(out)
}

/// Row-major independent dense projection `X @ W^T`, with `W` `[out,in]`.
pub fn linear(
    input: &[f64],
    weight: &[f64],
    in_width: usize,
    out_width: usize,
) -> Result<Vec<f64>, ReferenceError> {
    if in_width == 0
        || out_width == 0
        || !input.len().is_multiple_of(in_width)
        || in_width.checked_mul(out_width) != Some(weight.len())
    {
        return Err(ReferenceError::Shape);
    }
    let size = (input.len() / in_width)
        .checked_mul(out_width)
        .ok_or(ReferenceError::Shape)?;
    let mut result = Vec::with_capacity(size);
    for row in input.chunks_exact(in_width) {
        for w in weight.chunks_exact(in_width) {
            result.push(dot(row, w));
        }
    }
    Ok(result)
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// LiLLM's standalone GatedNorm scalar oracle. Matrices are `[out,in]`.
pub fn gated_norm(
    input: &[f64],
    gamma: &[f64],
    epsilon: f64,
    down: &[f64],
    up: &[f64],
    rank: usize,
) -> Result<Vec<f64>, ReferenceError> {
    let width = gamma.len();
    let mut z = rms_norm(input, gamma, epsilon)?;
    let mut hidden = linear(&z, down, width, rank)?;
    for x in &mut hidden {
        *x *= sigmoid(*x);
    }
    for (z, logit) in z.iter_mut().zip(linear(&hidden, up, rank, width)?) {
        *z *= sigmoid(logit);
    }
    Ok(z)
}

fn sigmoid(x: f64) -> f64 {
    let exp = (-x.abs()).exp();
    if x < 0.0 {
        exp / (1.0 + exp)
    } else {
        1.0 / (1.0 + exp)
    }
}

/// ReLU² MLP, with `[hidden,width]` up and `[width,hidden]` down matrices [R03].
pub fn relu2(
    input: &[f64],
    up: &[f64],
    down: &[f64],
    width: usize,
    hidden: usize,
) -> Result<Vec<f64>, ReferenceError> {
    let mut activation = linear(input, up, width, hidden)?;
    for x in &mut activation {
        *x = x.max(0.0).powi(2);
    }
    linear(&activation, down, hidden, width)
}

/// SwiGLU MLP, with `[hidden,width]` gate/up and `[width,hidden]` down [R04].
pub fn swiglu(
    input: &[f64],
    gate: &[f64],
    up: &[f64],
    down: &[f64],
    width: usize,
    hidden: usize,
) -> Result<Vec<f64>, ReferenceError> {
    let mut activation = linear(input, gate, width, hidden)?;
    for (g, u) in activation.iter_mut().zip(linear(input, up, width, hidden)?) {
        *g *= sigmoid(*g) * u;
    }
    linear(&activation, down, hidden, width)
}

/// Dimensions of a single or batched grouped-query attention operation.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    /// Batch size.
    pub batch: usize,
    /// Query head count.
    pub query_heads: usize,
    /// Key/value head count.
    pub kv_heads: usize,
    /// Number of query positions.
    pub queries: usize,
    /// Number of keys/values.
    pub keys: usize,
    /// Head width.
    pub head_dim: usize,
}

/// F64 weighted values and softmax probabilities, both row-major.
#[derive(Debug)]
pub struct AttentionOutput {
    /// Concatenated heads `[B,Tq,Hq*D]`, before the output projection.
    pub values: Vec<f64>,
    /// Attention probabilities `[B,Hq,Tq,Tk]`.
    pub probabilities: Vec<f64>,
}

/// GQA with explicit additive mask `[B,1,Tq,Tk]` (negative infinity excludes
/// a key). Query head `h` uses key/value head `h / (Hq/Hkv)`. Inputs are
/// `[B,Hq,Tq,D]`, `[B,Hkv,Tk,D]` and `[B,Hkv,Tk,D]`. [R03, R04]
pub fn gqa_attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    mask: &[f64],
    s: AttentionShape,
) -> Result<AttentionOutput, ReferenceError> {
    let AttentionShape {
        batch: b,
        query_heads: hq,
        kv_heads: hk,
        queries: tq,
        keys: tk,
        head_dim: d,
    } = s;
    let product = |dims: &[usize]| dims.iter().try_fold(1usize, |n, &w| n.checked_mul(w));
    let prob_size = product(&[b, hq, tq, tk]).ok_or(ReferenceError::Shape)?;
    if [b, hq, hk, tq, tk, d].contains(&0)
        || !hq.is_multiple_of(hk)
        || product(&[b, hq, tq, d]) != Some(q.len())
        || product(&[b, hk, tk, d]) != Some(k.len())
        || k.len() != v.len()
        || product(&[b, tq, tk]) != Some(mask.len())
    {
        return Err(ReferenceError::Shape);
    }
    let mut values = vec![0.0; q.len()];
    let mut probabilities = vec![0.0; prob_size];
    let scale = (d as f64).sqrt().recip();
    for bb in 0..b {
        for h in 0..hq {
            let base = (bb * hk + h / (hq / hk)) * tk;
            for t in 0..tq {
                let q_start = ((bb * hq + h) * tq + t) * d;
                let out = ((bb * tq + t) * hq + h) * d;
                let start = ((bb * hq + h) * tq + t) * tk;
                let probs = &mut probabilities[start..start + tk];
                let mut top = f64::NEG_INFINITY;
                for (p, value) in probs.iter_mut().enumerate() {
                    let bias = mask[(bb * tq + t) * tk + p];
                    let at = (base + p) * d;
                    *value = if bias == f64::NEG_INFINITY {
                        bias
                    } else {
                        dot(&q[q_start..q_start + d], &k[at..at + d]) * scale + bias
                    };
                    top = top.max(*value);
                }
                if top == f64::NEG_INFINITY {
                    probs.fill(0.0);
                    continue;
                }
                let mut denom = 0.0;
                for p in &mut *probs {
                    *p = (*p - top).exp();
                    denom += *p;
                }
                for (p, value) in probs.iter_mut().enumerate() {
                    *value /= denom;
                    let at = (base + p) * d;
                    for i in 0..d {
                        values[out + i] += *value * v[at + i];
                    }
                }
            }
        }
    }
    Ok(AttentionOutput {
        values,
        probabilities,
    })
}

/// `x - max(x) - log(sum(exp(x-max(x))))` per `width`-element row.
pub fn log_softmax(input: &[f64], width: usize) -> Result<Vec<f64>, ReferenceError> {
    if width == 0 || !input.len().is_multiple_of(width) {
        return Err(ReferenceError::Shape);
    }
    let mut out = Vec::with_capacity(input.len());
    for row in input.chunks_exact(width) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom = row.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
        out.extend(row.iter().map(|x| (x - max) - denom));
    }
    Ok(out)
}

/// Mean and summed f64 negative log likelihood over selected targets.
#[derive(Clone, Copy, Debug)]
pub struct CrossEntropy {
    /// Average selected NLL.
    pub loss: f64,
    /// Sum of the selected NLLs.
    pub sum_nll: f64,
    /// Number of selected targets.
    pub n_valid: usize,
}

/// Cross-entropy for `[rows,vocab]` logits, one ID and inclusion flag per row.
/// Masked rows do not contribute and their IDs may be arbitrary. [R26]
pub fn cross_entropy(
    logits: &[f64],
    targets: &[i64],
    mask: &[bool],
    vocab: usize,
) -> Result<CrossEntropy, ReferenceError> {
    if vocab == 0
        || targets.len() != mask.len()
        || targets.len().checked_mul(vocab) != Some(logits.len())
    {
        return Err(ReferenceError::Shape);
    }
    let logp = log_softmax(logits, vocab)?;
    let mut sum_nll = 0.0;
    let mut n_valid = 0;
    for (i, (&token, &valid)) in targets.iter().zip(mask).enumerate() {
        if !valid {
            continue;
        }
        let token = usize::try_from(token).map_err(|_| ReferenceError::Target)?;
        if token >= vocab {
            return Err(ReferenceError::Target);
        }
        sum_nll -= logp[i * vocab + token];
        n_valid += 1;
    }
    if n_valid == 0 {
        return Err(ReferenceError::NoValidTargets);
    }
    Ok(CrossEntropy {
        loss: sum_nll / n_valid as f64,
        sum_nll,
        n_valid,
    })
}
