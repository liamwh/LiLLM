use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;

use lillm_core::registry::ParamSpec;
use lillm_data::tokenizer::{BpeTokenizer, SpecialToken, hf::byte_level_string};

use crate::bundle::{ExportError, VerifiedBundle};
use crate::capability::GgufPrecision;
use crate::export_support::{MAX_METADATA, MAX_WEIGHTS, invalid, io};

const ALIGNMENT: u64 = 32;
const U32: u32 = 4;
const I32: u32 = 5;
const F32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const GGML_F32: u32 = 0;
const GGML_Q8_0: u32 = 8;
const GGML_Q4_K: u32 = 12;
const GGML_Q5_K: u32 = 13;
const GGML_Q6_K: u32 = 14;
pub(super) const MAX_FILE: usize = MAX_WEIGHTS + MAX_METADATA;

pub(super) fn write(path: &Path, bundle: &VerifiedBundle) -> Result<(), ExportError> {
    let mut metadata = Metadata::default();
    let cfg = bundle.config();
    let s = cfg.shape();
    metadata.string("general.architecture", "qwen3");
    metadata.string("general.name", "LiLLM Qwen3 compatible");
    metadata.u32("general.alignment", ALIGNMENT as u32);
    metadata.u32("general.file_type", 0); // LLAMA_FTYPE_ALL_F32
    for (field, n) in [
        ("qwen3.context_length", s.context_length),
        ("qwen3.embedding_length", s.d_model),
        ("qwen3.block_count", s.n_layers as usize),
        ("qwen3.feed_forward_length", s.mlp.hidden),
        ("qwen3.attention.head_count", s.n_q_heads),
        ("qwen3.attention.head_count_kv", s.n_kv_heads),
        ("qwen3.attention.key_length", s.d_head),
        ("qwen3.attention.value_length", s.d_head),
        ("qwen3.rope.dimension_count", s.d_head),
        ("qwen3.vocab_size", s.vocab_size),
    ] {
        metadata.u32(
            field,
            u32::try_from(n).map_err(|_| invalid(format!("GGUF {field} exceeds u32")))?,
        );
    }
    metadata.f32("qwen3.rope.freq_base", s.attention.rope_base as f32);
    metadata.f32(
        "qwen3.attention.layer_norm_rms_epsilon",
        cfg.norm().epsilon as f32,
    );
    token_metadata(&mut metadata, bundle.tokenizer())?;

    let source = bundle.tensors()?;
    let layout = bundle.layout();
    let mut offsets = Vec::with_capacity(layout.len());
    let mut descriptors = Vec::new();
    let mut offset = 0;
    for spec in layout {
        let tensor = source.tensor(&spec.name)?;
        let name = tensor_name(spec)?;
        append_string(&mut descriptors, &name);
        append_u32(&mut descriptors, spec.shape.len() as u32);
        // Both formats store contiguous input channels; GGML lists dimensions
        // fastest first (`[in,out]`), so reverse the descriptors, not the data.
        for &dim in spec.shape.iter().rev() {
            append_u64(&mut descriptors, dim as u64);
        }
        append_u32(&mut descriptors, GGML_F32);
        append_u64(&mut descriptors, offset);
        offsets.push(offset);
        offset = aligned(offset + tensor.data().len() as u64)?;
    }
    let header_len = 24usize + metadata.bytes.len() + descriptors.len();
    let data_start = aligned(header_len as u64)?;
    if header_len > MAX_METADATA || data_start + offset > MAX_FILE as u64 {
        return Err(invalid(
            "GGUF header or weights exceed the export size bound",
        ));
    }
    let file = File::create_new(path).map_err(io(path))?;
    let mut writer = BufWriter::new(file);
    let zero = [0; ALIGNMENT as usize];
    let write = || -> std::io::Result<()> {
        writer.write_all(b"GGUF")?;
        writer.write_all(&3u32.to_le_bytes())?;
        writer.write_all(&(layout.len() as u64).to_le_bytes())?;
        writer.write_all(&metadata.count.to_le_bytes())?;
        writer.write_all(&metadata.bytes)?;
        writer.write_all(&descriptors)?;
        writer.write_all(&zero[..data_start as usize - header_len])
    };
    let mut write = write;
    write().map_err(io(path))?;
    let mut end = 0;
    for (spec, start) in layout.iter().zip(offsets) {
        let tensor = source.tensor(&spec.name)?;
        writer
            .write_all(&zero[..(start - end) as usize])
            .map_err(io(path))?;
        writer.write_all(tensor.data()).map_err(io(path))?;
        end = start + tensor.data().len() as u64;
    }
    writer
        .write_all(&zero[..(offset - end) as usize])
        .map_err(io(path))?;
    writer.flush().map_err(io(path))?;
    writer.get_ref().sync_all().map_err(io(path))
}

fn tensor_name(spec: &ParamSpec) -> Result<String, ExportError> {
    match spec.name.as_str() {
        "token_embd" => Ok("token_embd.weight".into()),
        "final_norm" => Ok("output_norm.weight".into()),
        "output" => Ok("output.weight".into()),
        name => {
            let (layer, field) = name
                .strip_prefix("blocks.")
                .and_then(|n| n.split_once('.'))
                .ok_or_else(|| invalid(format!("no Qwen3 tensor mapping for {name}")))?;
            // The chosen family fixes the known registry names. Break rather
            // than blindly guessing if the registry grows a new tensor role.
            if ![
                "attn_norm",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "attn_q_norm",
                "attn_k_norm",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ]
            .contains(&field)
            {
                return Err(invalid(format!("no Qwen3 tensor mapping for {name}")));
            }
            Ok(format!("blk.{layer}.{field}.weight"))
        }
    }
}

fn token_metadata(metadata: &mut Metadata, tokenizer: &BpeTokenizer) -> Result<(), ExportError> {
    let mut tokens = Vec::with_capacity(tokenizer.vocab_size());
    let mut types = Vec::with_capacity(tokenizer.vocab_size());
    for id in 0..tokenizer.vocab_size() as u16 {
        if let Some(special) = SpecialToken::from_id(id) {
            types.push(3); // GGUF CONTROL, parsed only when explicitly enabled.
            tokens.push(tokenizer.specials().get(special).into());
        } else {
            // GPT-2 BPE singleton bytes are alphabet symbols, not the separate
            // SentencePiece `<0xAB>` fallback type.
            types.push(1); // GGUF NORMAL
            let bytes = tokenizer
                .token_bytes(id)
                .ok_or_else(|| invalid("tokenizer has a non-contiguous vocabulary"))?;
            tokens.push(byte_level_string(bytes));
        }
    }
    metadata.string("tokenizer.ggml.model", "gpt2");
    metadata.string("tokenizer.ggml.pre", "qwen2");
    metadata.strings(
        "tokenizer.ggml.tokens",
        tokens.iter().map(String::as_str),
        tokens.len(),
    );
    metadata.ints("tokenizer.ggml.token_type", &types);
    let merges: Vec<_> = tokenizer
        .merges()
        .iter()
        .map(|m| {
            format!(
                "{} {}",
                tokens[usize::from(m.left)],
                tokens[usize::from(m.right)]
            )
        })
        .collect();
    metadata.strings(
        "tokenizer.ggml.merges",
        merges.iter().map(String::as_str),
        merges.len(),
    );
    metadata.u32(
        "tokenizer.ggml.padding_token_id",
        u32::from(tokenizer.pad_id()),
    );
    metadata.u32("tokenizer.ggml.bos_token_id", u32::from(tokenizer.bos_id()));
    metadata.u32("tokenizer.ggml.eos_token_id", u32::from(tokenizer.eos_id()));
    metadata.u32("tokenizer.ggml.eot_token_id", u32::from(tokenizer.sep_id()));
    metadata.boolean("tokenizer.ggml.add_bos_token", false);
    metadata.boolean("tokenizer.ggml.add_eos_token", false);
    metadata.boolean("tokenizer.ggml.add_space_prefix", false);
    Ok(())
}

#[derive(Default)]
struct Metadata {
    bytes: Vec<u8>,
    count: u64,
}
impl Metadata {
    fn value(&mut self, name: &str, ty: u32) {
        self.count += 1;
        append_string(&mut self.bytes, name);
        append_u32(&mut self.bytes, ty);
    }
    fn string(&mut self, name: &str, value: &str) {
        self.value(name, STRING);
        append_string(&mut self.bytes, value);
    }
    fn u32(&mut self, name: &str, value: u32) {
        self.value(name, U32);
        append_u32(&mut self.bytes, value);
    }
    fn f32(&mut self, name: &str, value: f32) {
        self.value(name, F32);
        append_u32(&mut self.bytes, value.to_bits());
    }
    fn boolean(&mut self, name: &str, value: bool) {
        self.value(name, BOOL);
        self.bytes.push(u8::from(value));
    }
    fn strings<'a>(&mut self, name: &str, values: impl Iterator<Item = &'a str>, len: usize) {
        self.value(name, ARRAY);
        append_u32(&mut self.bytes, STRING);
        append_u64(&mut self.bytes, len as u64);
        for value in values {
            append_string(&mut self.bytes, value);
        }
    }
    fn ints(&mut self, name: &str, values: &[u32]) {
        self.value(name, ARRAY);
        append_u32(&mut self.bytes, I32);
        append_u64(&mut self.bytes, values.len() as u64);
        for &value in values {
            append_u32(&mut self.bytes, value);
        }
    }
}

fn append_u32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_le_bytes());
}
fn append_u64(out: &mut Vec<u8>, value: u64) {
    out.extend(value.to_le_bytes());
}
fn append_string(out: &mut Vec<u8>, value: &str) {
    append_u64(out, value.len() as u64);
    out.extend(value.as_bytes());
}
fn aligned(value: u64) -> Result<u64, ExportError> {
    value
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or_else(|| invalid("GGUF alignment overflow"))
}

/// Check the exact file type, layer inventory, tensor block layouts and
/// non-overlapping aligned offsets before passing the bytes to the validator.
/// llama.cpp then parses and executes the same staged artefact independently.
pub(super) fn inspect(
    path: &Path,
    layout: &[ParamSpec],
    precision: GgufPrecision,
    file_size: u64,
) -> Result<BTreeMap<String, usize>, ExportError> {
    let mut r = BufReader::new(File::open(path).map_err(io(path))?).take(MAX_METADATA as u64);
    let mut magic = [0; 4];
    r.read_exact(&mut magic).map_err(io(path))?;
    if &magic != b"GGUF"
        || read_u32(&mut r, path)? != 3
        || read_u64(&mut r, path)? != layout.len() as u64
    {
        return Err(invalid(
            "GGUF magic, version or tensor count differs from the requested export",
        ));
    }
    let mut remaining = layout
        .iter()
        .map(|spec| Ok((tensor_name(spec)?, spec)))
        .collect::<Result<BTreeMap<_, _>, ExportError>>()?;
    let metadata_len = read_u64(&mut r, path)?;
    if metadata_len > 256 {
        return Err(invalid("GGUF metadata field count is out of bounds"));
    }
    let mut keys = BTreeSet::new();
    let mut file_type = None;
    let mut alignment = ALIGNMENT;
    for _ in 0..metadata_len {
        let key = read_string(&mut r, path, 128)?;
        let ty = read_u32(&mut r, path)?;
        if key == "general.file_type" && ty == U32 {
            file_type = Some(read_u32(&mut r, path)?);
        } else if key == "general.alignment" && ty == U32 {
            alignment = u64::from(read_u32(&mut r, path)?);
        } else {
            skip_value(&mut r, path, ty, true)?;
        }
        if !keys.insert(key) {
            return Err(invalid("GGUF contains a duplicate metadata key"));
        }
    }
    let expected_type = match precision {
        GgufPrecision::F32 => 0,
        GgufPrecision::Q8_0 => 7,
        GgufPrecision::Q4KM => 15,
    };
    if file_type != Some(expected_type) || alignment != ALIGNMENT {
        return Err(invalid(
            "GGUF file type or alignment differs from the requested export",
        ));
    }
    let mut types = BTreeMap::new();
    let mut ranges = Vec::with_capacity(layout.len());
    for _ in layout {
        let name = read_string(&mut r, path, 128)?;
        let spec = remaining
            .remove(&name)
            .ok_or_else(|| invalid(format!("GGUF has unexpected or duplicate tensor {name}")))?;
        if read_u32(&mut r, path)? as usize != spec.shape.len() {
            return Err(invalid(format!("GGUF rank differs for {name}")));
        }
        for &dim in spec.shape.iter().rev() {
            if read_u64(&mut r, path)? != dim as u64 {
                return Err(invalid(format!("GGUF shape differs for {name}")));
            }
        }
        let ty = read_u32(&mut r, path)?;
        let (block, bytes, label) = match (precision, spec.shape.len(), ty) {
            (GgufPrecision::F32, _, GGML_F32) | (_, 1, GGML_F32) => (1, 4, "f32"),
            (GgufPrecision::Q8_0, 2, GGML_Q8_0) => (32, 34, "q8_0"),
            (GgufPrecision::Q4KM, 2, GGML_Q4_K) => (256, 144, "q4_k"),
            (GgufPrecision::Q4KM, 2, GGML_Q5_K) => (256, 176, "q5_k"),
            (GgufPrecision::Q4KM, 2, GGML_Q6_K) => (256, 210, "q6_k"),
            _ => {
                return Err(invalid(format!(
                    "GGUF tensor {name} has unexpected type {ty}; no quantiser fallback is accepted"
                )));
            }
        };
        if !(spec.shape.last().copied().unwrap_or_default() as u64).is_multiple_of(block) {
            return Err(invalid(format!("GGUF tensor {name} is not block-aligned")));
        }
        let offset = read_u64(&mut r, path)?;
        if !offset.is_multiple_of(ALIGNMENT) {
            return Err(invalid(format!("GGUF tensor {name} offset is not aligned")));
        }
        let end = offset
            .checked_add(spec.count.get() / block * bytes)
            .ok_or_else(|| invalid("GGUF tensor offset overflow"))?;
        ranges.push((offset, end));
        *types.entry(label.to_owned()).or_default() += 1;
    }
    if precision == GgufPrecision::Q4KM && !types.contains_key("q4_k") {
        return Err(invalid("Q4_K_M did not produce any Q4_K tensors"));
    }
    ranges.sort_unstable();
    let mut end = 0;
    for (start, next) in ranges {
        if start != aligned(end)? {
            return Err(invalid(
                "GGUF tensor data overlaps or leaves a non-padding gap",
            ));
        }
        end = next;
    }
    let header_len = r.get_mut().stream_position().map_err(io(path))?;
    let start = aligned(header_len)?;
    let total = start
        .checked_add(aligned(end)?)
        .ok_or_else(|| invalid("GGUF file length overflow"))?;
    let unpadded_total = start
        .checked_add(end)
        .ok_or_else(|| invalid("GGUF file length overflow"))?;
    if !(unpadded_total..=total).contains(&file_size) {
        return Err(invalid(
            "GGUF tensor data exceeds file length or has trailing data",
        ));
    }
    Ok(types)
}

fn read_u32(r: &mut impl Read, path: &Path) -> Result<u32, ExportError> {
    let mut b = [0; 4];
    r.read_exact(&mut b).map_err(io(path))?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read, path: &Path) -> Result<u64, ExportError> {
    let mut b = [0; 8];
    r.read_exact(&mut b).map_err(io(path))?;
    Ok(u64::from_le_bytes(b))
}
fn read_string(r: &mut impl Read, path: &Path, max: u64) -> Result<String, ExportError> {
    let n = read_u64(r, path)?;
    if n > max {
        return Err(invalid("GGUF string exceeds its declared field bound"));
    }
    let mut bytes = vec![0; n as usize];
    r.read_exact(&mut bytes).map_err(io(path))?;
    String::from_utf8(bytes).map_err(|error| invalid(format!("GGUF string is not UTF-8: {error}")))
}
fn skip_value(
    r: &mut impl Read,
    path: &Path,
    ty: u32,
    allow_array: bool,
) -> Result<(), ExportError> {
    match ty {
        ARRAY if allow_array => {
            let inner = read_u32(r, path)?;
            let n = read_u64(r, path)?;
            if n > u16::MAX as u64 {
                return Err(invalid("GGUF metadata array exceeds its bound"));
            }
            for _ in 0..n {
                skip_value(r, path, inner, false)?;
            }
            Ok(())
        }
        _ => {
            let n = match ty {
                0 | 1 | BOOL => 1,
                2 | 3 => 2,
                U32 | I32 | F32 => 4,
                10..=12 => 8,
                STRING => read_u64(r, path)?,
                _ => return Err(invalid(format!("unsupported GGUF metadata type {ty}"))),
            };
            // 'Take' skips arbitrary strings without allocating; read to the
            // exact end to reject truncation rather than seeking past EOF.
            if n > MAX_METADATA as u64
                || std::io::copy(&mut r.take(n), &mut std::io::sink()).map_err(io(path))? != n
            {
                return Err(invalid("GGUF metadata value is truncated or oversized"));
            }
            Ok(())
        }
    }
}
