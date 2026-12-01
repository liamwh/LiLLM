use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use lillm_core::config::{Activation, Injection, ModelConfig, RopeLayout};

use crate::bundle::{ExportError, VerifiedBundle};
use crate::export_support::{invalid, io};

pub(super) const OPSET: u64 = 18;
const F32: u64 = 1;
const I64: u64 = 7;
const BOOL: u64 = 9;

pub(super) fn write(
    path: &Path,
    bundle: &VerifiedBundle,
    loops: Option<u32>,
) -> Result<(), ExportError> {
    let mut graph = Graph::default();
    graph.decoder(bundle.config(), loops);
    let tensors = bundle.tensors()?;
    // Stream raw initialisers directly from the verified SafeTensors snapshot.
    // Their graph field lengths and tensor headers are small and checked first.
    let mut len = graph.data.len();
    let mut initialisers = Vec::new();
    for spec in bundle.layout() {
        let tensor = tensors.tensor(&spec.name)?;
        let header = tensor_header(&spec.name, F32, &spec.shape);
        let mut raw = Vec::new();
        length(&mut raw, 9, tensor.data().len());
        let mut field = Vec::new();
        length(
            &mut field,
            5,
            header.len() + raw.len() + tensor.data().len(),
        );
        field.extend(header);
        field.extend(raw);
        len = len
            .checked_add(field.len() + tensor.data().len())
            .ok_or_else(|| invalid("ONNX graph size overflow"))?;
        initialisers.push((field, tensor));
    }
    let mut envelope = Vec::new();
    integer(&mut envelope, 1, 9); // ModelProto.ir_version
    text(&mut envelope, 2, "LiLLM");
    text(&mut envelope, 3, env!("CARGO_PKG_VERSION"));
    let mut ops = Vec::new();
    integer(&mut ops, 2, OPSET); // OperatorSetIdProto.version, default domain
    message(&mut envelope, 8, &ops);
    length(&mut envelope, 7, len); // ModelProto.graph
    let file = File::create_new(path).map_err(io(path))?;
    let mut out = BufWriter::new(file);
    out.write_all(&envelope).map_err(io(path))?;
    out.write_all(&graph.data).map_err(io(path))?;
    for (header, tensor) in initialisers {
        out.write_all(&header).map_err(io(path))?;
        out.write_all(tensor.data()).map_err(io(path))?;
    }
    out.flush().map_err(io(path))?;
    out.get_ref().sync_all().map_err(io(path))
}

#[derive(Default)]
struct Graph {
    data: Vec<u8>,
    id: usize,
    transposed: BTreeMap<String, String>,
}

struct Shared {
    allowed: String,
    nonempty: String,
    cos: String,
    sin: String,
    real_channels: String,
    imaginary_channels: String,
    zero: String,
    neg_inf: String,
    epsilon: String,
    scale: String,
}

impl Graph {
    fn name(&mut self) -> String {
        self.id += 1;
        format!("n{}", self.id)
    }

    fn op(&mut self, kind: &str, inputs: &[&str], attrs: &[(&str, &[i64])]) -> String {
        let name = self.name();
        self.write_node(kind, inputs, attrs, &name);
        name
    }

    fn write_node(&mut self, kind: &str, inputs: &[&str], attrs: &[(&str, &[i64])], output: &str) {
        let mut node = Vec::new();
        for input in inputs {
            text(&mut node, 1, input);
        }
        text(&mut node, 2, output);
        text(&mut node, 4, kind);
        for (name, value) in attrs {
            let mut attr = Vec::new();
            text(&mut attr, 1, name);
            if ["perm"].contains(name) {
                integer(&mut attr, 20, 7); // INTS
                for &v in *value {
                    integer(&mut attr, 8, v as u64);
                }
            } else {
                integer(&mut attr, 20, 2); // INT
                integer(&mut attr, 3, value[0] as u64);
            }
            message(&mut node, 5, &attr);
        }
        message(&mut self.data, 1, &node);
    }

    fn init(&mut self, kind: u64, shape: &[usize], bytes: &[u8]) -> String {
        let name = self.name();
        let mut tensor = tensor_header(&name, kind, shape);
        message(&mut tensor, 9, bytes);
        message(&mut self.data, 5, &tensor);
        name
    }

    fn i64(&mut self, value: i64) -> String {
        self.init(I64, &[], &value.to_le_bytes())
    }
    fn f32(&mut self, value: f32) -> String {
        self.init(F32, &[], &value.to_le_bytes())
    }
    fn vector_i64(&mut self, values: &[i64]) -> String {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.init(I64, &[values.len()], &bytes)
    }
    fn vector_f32(&mut self, values: impl Iterator<Item = f32>, len: usize) -> String {
        let bytes: Vec<_> = values.flat_map(|x| x.to_le_bytes()).collect();
        self.init(F32, &[len], &bytes)
    }

    fn cast(&mut self, input: &str, to: u64) -> String {
        self.op("Cast", &[input], &[("to", &[to as i64])])
    }
    fn unsqueeze(&mut self, input: &str, axes: &[i64]) -> String {
        let axes = self.vector_i64(axes);
        self.op("Unsqueeze", &[input, &axes], &[])
    }
    fn reshape(&mut self, input: &str, dims: &[i64]) -> String {
        let dims = self.vector_i64(dims);
        self.op("Reshape", &[input, &dims], &[])
    }
    fn transpose(&mut self, input: &str, perm: &[i64]) -> String {
        self.op("Transpose", &[input], &[("perm", perm)])
    }
    fn reduce(&mut self, op: &str, input: &str) -> String {
        let axes = self.vector_i64(&[-1]);
        self.op(op, &[input, &axes], &[("keepdims", &[1])])
    }

    /// `[... ,in] @ W^T` uses one transposition per physical matrix even
    /// when a recurrent block references the matrix many times.
    fn linear(&mut self, input: &str, weight: &str) -> String {
        let weight_t = if let Some(name) = self.transposed.get(weight) {
            name.clone()
        } else {
            let name = self.transpose(weight, &[1, 0]);
            self.transposed.insert(weight.into(), name.clone());
            name
        };
        self.op("MatMul", &[input, &weight_t], &[])
    }

    /// `x / sqrt(mean(x*x, -1) + eps) * weight`, without a variance subtraction.
    fn rms(&mut self, input: &str, weight: &str, epsilon: &str) -> String {
        let squared = self.op("Mul", &[input, input], &[]);
        let mean = self.reduce("ReduceMean", &squared);
        let regularised = self.op("Add", &[&mean, epsilon], &[]);
        let root = self.op("Sqrt", &[&regularised], &[]);
        // Burn multiplies by the reciprocal rather than dividing the input.
        let inverse = self.op("Reciprocal", &[&root], &[]);
        let scaled = self.op("Mul", &[input, &inverse], &[]);
        self.op("Mul", &[&scaled, weight], &[])
    }

    /// Shared position encodings and key mask are built once. Logical order
    /// comes from `Range(T)`, never from explicit rotary position IDs.
    fn shared(&mut self, cfg: &ModelConfig) -> Shared {
        let s = cfg.shape();
        let zero = self.i64(0);
        let one = self.i64(1);
        let shape = self.op("Shape", &["input_ids"], &[]);
        let time = self.op("Gather", &[&shape, &one], &[]);
        let column = self.op("Range", &[&zero, &time, &one], &[]);
        let queries = self.unsqueeze(&column, &[1]);
        let keys = self.unsqueeze(&column, &[0]);
        let causal = self.op("LessOrEqual", &[&keys, &queries], &[]);
        let valid_keys = self.unsqueeze("attention_mask", &[1, 2, 3]);
        let allowed = self.op("And", &[&causal, &valid_keys], &[]);
        let allowed_i = self.cast(&allowed, I64);
        let number_valid = self.reduce("ReduceSum", &allowed_i);
        let nonempty = self.op("Greater", &[&number_valid, &zero], &[]);

        let n = s.d_head / 2;
        let exponent = (-s.attention.rope_base.ln() / n as f64) as f32;
        let freq = self.vector_f32((0..n).map(|i| (i as f32 * exponent).exp()), n);
        let pos = self.cast("position_ids", F32);
        let pos = self.unsqueeze(&pos, &[1, 3]);
        let angles = self.op("Mul", &[&pos, &freq], &[]);
        let (a, b): (Vec<_>, Vec<_>) = match s.attention.rope_layout {
            RopeLayout::Adjacent => (
                (0..n).map(|i| (2 * i) as i64).collect(),
                (0..n).map(|i| (2 * i + 1) as i64).collect(),
            ),
            RopeLayout::SplitHalf => (
                (0..n as i64).collect(),
                (n as i64..s.d_head as i64).collect(),
            ),
        };
        Shared {
            allowed,
            nonempty,
            cos: self.op("Cos", &[&angles], &[]),
            sin: self.op("Sin", &[&angles], &[]),
            real_channels: self.vector_i64(&a),
            imaginary_channels: self.vector_i64(&b),
            zero: self.f32(0.0),
            neg_inf: self.f32(f32::NEG_INFINITY),
            epsilon: self.f32(cfg.norm().epsilon as f32),
            scale: self.f32((s.d_head as f64).sqrt() as f32),
        }
    }

    /// Rotate `[B,H,T,D]` in the precise adjacent or split-half convention.
    fn rope(&mut self, input: &str, cfg: &ModelConfig, shared: &Shared) -> String {
        let a = self.op(
            "Gather",
            &[input, &shared.real_channels],
            &[("axis", &[-1])],
        );
        let b = self.op(
            "Gather",
            &[input, &shared.imaginary_channels],
            &[("axis", &[-1])],
        );
        let ac = self.op("Mul", &[&a, &shared.cos], &[]);
        let bs = self.op("Mul", &[&b, &shared.sin], &[]);
        let a_rot = self.op("Sub", &[&ac, &bs], &[]);
        let asi = self.op("Mul", &[&a, &shared.sin], &[]);
        let bc = self.op("Mul", &[&b, &shared.cos], &[]);
        let b_rot = self.op("Add", &[&asi, &bc], &[]);
        match cfg.shape().attention.rope_layout {
            RopeLayout::Adjacent => {
                let a = self.unsqueeze(&a_rot, &[-1]);
                let b = self.unsqueeze(&b_rot, &[-1]);
                let pairs = self.op("Concat", &[&a, &b], &[("axis", &[-1])]);
                self.reshape(&pairs, &[0, 0, 0, cfg.shape().d_head as i64])
            }
            RopeLayout::SplitHalf => self.op("Concat", &[&a_rot, &b_rot], &[("axis", &[-1])]),
        }
    }

    /// Batch-matmul broadcasts a size-one group dimension on K/V, rather than
    /// materialising repeated key/value heads. Softmax never sees an all-Inf
    /// row: empty rows are reset before softmax, and explicitly zeroed after.
    fn attention(
        &mut self,
        q: &str,
        k: &str,
        v: &str,
        cfg: &ModelConfig,
        shared: &Shared,
    ) -> String {
        let s = cfg.shape();
        let q = self.reshape(
            q,
            &[
                0,
                s.n_kv_heads as i64,
                (s.n_q_heads / s.n_kv_heads) as i64,
                -1,
                s.d_head as i64,
            ],
        );
        let kt = self.transpose(k, &[0, 1, 3, 2]);
        let kt = self.unsqueeze(&kt, &[2]);
        let scores = self.op("MatMul", &[&q, &kt], &[]);
        let scores = self.op("Div", &[&scores, &shared.scale], &[]);
        let masked = self.op("Where", &[&shared.allowed, &scores, &shared.neg_inf], &[]);
        let safe = self.op("Where", &[&shared.nonempty, &masked, &shared.zero], &[]);
        let probs = self.op("Softmax", &[&safe], &[("axis", &[-1])]);
        let probs = self.op("Where", &[&shared.allowed, &probs, &shared.zero], &[]);
        let v = self.unsqueeze(v, &[2]);
        let context = self.op("MatMul", &[&probs, &v], &[]);
        let context = self.reshape(&context, &[0, s.n_q_heads as i64, -1, s.d_head as i64]);
        let context = self.transpose(&context, &[0, 2, 1, 3]);
        self.reshape(&context, &[0, 0, s.d_model as i64])
    }

    fn block(&mut self, block: u32, residual: &str, cfg: &ModelConfig, shared: &Shared) -> String {
        let s = cfg.shape();
        let name = |param| format!("blocks.{block}.{param}");
        let normed = self.rms(residual, &name("attn_norm"), &shared.epsilon);
        let mut project = |param, heads, normalisation| {
            let projection = self.linear(&normed, &name(param));
            let expanded = self.reshape(&projection, &[0, 0, heads as i64, s.d_head as i64]);
            let projected = self.transpose(&expanded, &[0, 2, 1, 3]);
            if let Some(norm) = normalisation {
                let scale = if s.attention.qk_norm {
                    self.rms(&projected, &name(norm), &shared.epsilon)
                } else {
                    projected
                };
                self.rope(&scale, cfg, shared)
            } else {
                projected
            }
        };
        let q = project("attn_q", s.n_q_heads, Some("attn_q_norm"));
        let k = project("attn_k", s.n_kv_heads, Some("attn_k_norm"));
        let v = project("attn_v", s.n_kv_heads, None);
        let attended = self.attention(&q, &k, &v, cfg, shared);
        let projected = self.linear(&attended, &name("attn_output"));
        let x = self.op("Add", &[residual, &projected], &[]);
        let normed = self.rms(&x, &name("ffn_norm"), &shared.epsilon);
        let up = self.linear(&normed, &name("ffn_up"));
        let activated = match s.mlp.activation {
            Activation::Relu2 => {
                let relu = self.op("Relu", &[&up], &[]);
                self.op("Mul", &[&relu, &relu], &[])
            }
            Activation::Swiglu => {
                let gate = self.linear(&normed, &name("ffn_gate"));
                let sigmoid = self.op("Sigmoid", &[&gate], &[]);
                let silu = self.op("Mul", &[&gate, &sigmoid], &[]);
                self.op("Mul", &[&silu, &up], &[])
            }
        };
        let down = self.linear(&activated, &name("ffn_down"));
        self.op("Add", &[&x, &down], &[])
    }

    fn decoder(&mut self, cfg: &ModelConfig, loops: Option<u32>) {
        let s = cfg.shape();
        text(&mut self.data, 2, "LiLLM full-prefix decoder");
        let input_dims = [Dim::Symbol("batch"), Dim::Symbol("sequence")];
        for (name, kind) in [
            ("input_ids", I64),
            ("attention_mask", BOOL),
            ("position_ids", I64),
        ] {
            message(&mut self.data, 11, &value(name, kind, &input_dims));
        }
        let shared = self.shared(cfg);
        let mut x = self.op("Gather", &["token_embd", "input_ids"], &[]);
        if let (Some(recurrence), Some(depth)) = (cfg.recurrence(), loops) {
            let p = recurrence.prelude_layers;
            let end = p + recurrence.core_layers;
            for i in 0..p {
                x = self.block(i, &x, cfg, &shared);
            }
            let injection = if depth > 1 && recurrence.injection == Injection::Reinject {
                let alpha = if recurrence.injection_learned {
                    "loop_injection_alpha".into()
                } else {
                    self.f32(recurrence.injection_alpha as f32)
                };
                Some(self.op("Mul", &[&x, &alpha], &[]))
            } else {
                None
            };
            for iteration in 0..depth {
                if iteration > 0
                    && let Some(alpha_prelude) = &injection
                {
                    x = self.op("Add", &[&x, alpha_prelude], &[]);
                }
                for i in p..end {
                    x = self.block(i, &x, cfg, &shared);
                }
            }
            for i in end..s.n_layers {
                x = self.block(i, &x, cfg, &shared);
            }
        } else {
            for i in 0..s.n_layers {
                x = self.block(i, &x, cfg, &shared);
            }
        }
        let normed = self.rms(&x, "final_norm", &shared.epsilon);
        let head = if cfg.embeddings().tied {
            "token_embd"
        } else {
            "output"
        };
        let logits = self.linear(&normed, head);
        self.write_node("Identity", &[&logits], &[], "logits");
        message(
            &mut self.data,
            12,
            &value(
                "logits",
                F32,
                &[input_dims[0], input_dims[1], Dim::Fixed(s.vocab_size)],
            ),
        );
    }
}

#[derive(Clone, Copy)]
enum Dim {
    Symbol(&'static str),
    Fixed(usize),
}

fn value(name: &str, kind: u64, dims: &[Dim]) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim in dims {
        let mut dim_proto = Vec::new();
        match *dim {
            Dim::Symbol(name) => text(&mut dim_proto, 2, name),
            Dim::Fixed(n) => integer(&mut dim_proto, 1, n as u64),
        }
        message(&mut shape, 1, &dim_proto);
    }
    let mut tensor = Vec::new();
    integer(&mut tensor, 1, kind);
    message(&mut tensor, 2, &shape);
    let mut ty = Vec::new();
    message(&mut ty, 1, &tensor);
    let mut result = Vec::new();
    text(&mut result, 1, name);
    message(&mut result, 2, &ty);
    result
}

fn tensor_header(name: &str, kind: u64, shape: &[usize]) -> Vec<u8> {
    let mut tensor = Vec::new();
    for &d in shape {
        integer(&mut tensor, 1, d as u64);
    }
    integer(&mut tensor, 2, kind);
    text(&mut tensor, 8, name);
    tensor
}

// ONNX's published protobuf schema. All fields emitted here are varints or
// length-delimited; tensor raw_data follows little-endian ONNX rules.
fn integer(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(out, field << 3);
    varint(out, value);
}
fn length(out: &mut Vec<u8>, field: u64, len: usize) {
    varint(out, (field << 3) | 2);
    varint(out, len as u64);
}
fn message(out: &mut Vec<u8>, field: u64, value: &[u8]) {
    length(out, field, value.len());
    out.extend_from_slice(value);
}
fn text(out: &mut Vec<u8>, field: u64, value: &str) {
    message(out, field, value.as_bytes());
}
fn varint(out: &mut Vec<u8>, mut x: u64) {
    while x >= 128 {
        out.push(x as u8 | 128);
        x >>= 7;
    }
    out.push(x as u8);
}
