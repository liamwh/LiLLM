use std::io;

use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::{Device, Int, Tensor};
use burn::tensor::{DType, TensorData};
use lillm_core::model::{CaptureRequest, ForwardInput, LogicalLayer, Model};
use lillm_registry::specs::JobSpec;
use lillm_telemetry::events::{EventKind, InspectPayload, StreamKind};
use lillm_telemetry::jsonl::{EventClock, JsonlLog};
use lillm_train::config::Sha256Digest;
use lillm_train::worker::ChildContext;
use serde::Deserialize;
use serde_json::{Value, json};

use super::source::Source;
use super::{JobResult, check_depth, check_running, continuation, db, device, invalid, log};

const MAX_TOKENS: usize = 64;
const MAX_LAYERS: usize = 8;
const MAX_CAPTURE: usize = 512 * 1024;
const MAX_WEIGHT_SAMPLES: usize = 4096;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Attention {
        prompt: String,
        loop_count: Option<u32>,
        layers: Vec<Layer>,
        head: usize,
    },
    Activations {
        prompt: String,
        loop_count: Option<u32>,
        layers: Vec<Layer>,
    },
    Embeddings {
        token_ids: Vec<u16>,
    },
    Weights {
        parameter: String,
    },
    LoopDeltas {
        prompt: String,
        loop_count: u32,
    },
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    physical_block: usize,
    iteration: u32,
}

impl From<Layer> for LogicalLayer {
    fn from(layer: Layer) -> Self {
        Self {
            physical_block: layer.physical_block,
            iteration: layer.iteration,
        }
    }
}

#[tracing::instrument(skip_all, fields(job_id = %child.job_id()), err)]
pub(crate) async fn inspect(mut child: ChildContext) -> JobResult {
    let JobSpec::Inspect {
        checkpoint_id,
        request_json,
    } = &child.envelope().spec
    else {
        return Err(invalid("not an inspection job").into());
    };
    if serde_json::to_vec(request_json)?.len() > 8 * 1024 {
        return Err(invalid("inspection request exceeds 8 KiB").into());
    }
    let request = Request::deserialize(request_json)?;
    let db = db(&child).await?;
    let source = Source::resolve(&db, child.home(), *checkpoint_id).await?;
    let device = device(&child, false)?;
    let config = &source.manifest.metadata.model;
    let shape = config.shape();
    let prompt = |text: &str, loops| -> JobResult<Vec<u16>> {
        check_depth(config, loops)?;
        let tokens = continuation(&source.tokenizer, text);
        if text.is_empty() || tokens.len() > MAX_TOKENS.min(shape.context_length) {
            return Err(invalid(
                "inspect prompt must be nonempty and fit 64 tokens and the model context",
            )
            .into());
        }
        if tokens
            .len()
            .checked_mul(shape.vocab_size)
            .is_none_or(|n| n > 4 * 1024 * 1024)
        {
            return Err(invalid("inspection logits exceed their activation bound").into());
        }
        Ok(tokens)
    };
    enum Work {
        Capture {
            tokens: Vec<u16>,
            loops: Option<u32>,
            layers: Vec<Layer>,
            head: Option<usize>,
        },
        Embeddings(Vec<u16>),
        Weights(String),
        LoopDeltas(Vec<u16>, u32),
    }
    let work = match request {
        Request::Attention {
            prompt: text,
            loop_count,
            layers,
            head,
        } => {
            let tokens = prompt(&text, loop_count)?;
            check_capture(&layers, &[shape.n_q_heads, tokens.len(), tokens.len()])?;
            if head >= shape.n_q_heads {
                return Err(
                    invalid("attention head is outside the checkpoint's query heads").into(),
                );
            }
            Work::Capture {
                tokens,
                loops: loop_count,
                layers,
                head: Some(head),
            }
        }
        Request::Activations {
            prompt: text,
            loop_count,
            layers,
        } => {
            let tokens = prompt(&text, loop_count)?;
            check_capture(&layers, &[tokens.len(), shape.d_model])?;
            Work::Capture {
                tokens,
                loops: loop_count,
                layers,
                head: None,
            }
        }
        Request::Embeddings { token_ids } => {
            if !(1..=MAX_TOKENS).contains(&token_ids.len())
                || token_ids.iter().enumerate().any(|(i, id)| {
                    usize::from(*id) >= shape.vocab_size || token_ids[..i].contains(id)
                })
                || token_ids
                    .len()
                    .checked_mul(shape.d_model)
                    .is_none_or(|n| n > MAX_CAPTURE)
            {
                return Err(invalid("embedding selection requires up to 64 distinct in-vocabulary IDs within the capture bound").into());
            }
            Work::Embeddings(token_ids)
        }
        Request::Weights { parameter } => {
            if parameter.is_empty() || parameter.len() > 128 {
                return Err(
                    invalid("weight inspection requires a canonical parameter path").into(),
                );
            }
            Work::Weights(parameter)
        }
        Request::LoopDeltas {
            prompt: text,
            loop_count,
        } => {
            let tokens = prompt(&text, Some(loop_count))?;
            Work::LoopDeltas(tokens, loop_count)
        }
    };
    let model = source.load(&device)?;
    child.authorize_step()?;
    let mut output = log(&child, StreamKind::Metrics)?;
    let mut reporter = Reporter {
        log: &mut output,
        child: &child,
        source: &source,
        clock: EventClock::new(jiff::Timestamp::now()),
    };
    match work {
        Work::Capture {
            tokens,
            loops,
            layers,
            head,
        } => {
            let capture = CaptureRequest {
                layers: layers.into_iter().map(LogicalLayer::from).collect(),
                want_attention: head.is_some(),
                want_hidden: head.is_none(),
            };
            let result = model.forward_with_capture(input(&tokens, loops, &device), &capture)?;
            let length = tokens.len();
            // Burn enforces causality even though every non-padding key was admitted.
            let labels = reporter.labels(&tokens);
            for captured in result.captures {
                let layer = Some(captured.layer);
                if let (Some(head), Some(attention)) = (head, captured.attention) {
                    let scores =
                        values(attention.slice([0..1, head..head + 1, 0..length, 0..length]))?;
                    let matrix = scores
                        .chunks_exact(length)
                        .enumerate()
                        .map(|(query, row)| {
                            row.iter()
                                .enumerate()
                                .map(|(key, x)| (key <= query).then_some(*x))
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    reporter.append("attention", layer, json!({"loop_count":loops,"head":head,"tokens":labels,"probabilities":matrix}))?;
                }
                if let Some(hidden) = captured.hidden {
                    let data = values(hidden)?;
                    let rms = data
                        .chunks_exact(shape.d_model)
                        .map(|row| {
                            (row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()
                                / row.len() as f64)
                                .sqrt()
                        })
                        .collect::<Vec<_>>();
                    reporter.append("activations", layer, json!({"loop_count":loops,"tokens":labels,"shape":[length,shape.d_model],"rms_per_token":rms,"histogram":histogram(&data)}))?;
                }
            }
        }
        Work::Embeddings(ids) => {
            let param = capture_weights(&model, "token_embd", Some(&ids), &device)?;
            let axis = projection_axes(shape.d_model);
            let points = param
                .values
                .chunks_exact(shape.d_model)
                .zip(&ids)
                .map(|(row, id)| {
                    let [x, y] =
                        row.iter()
                            .zip(&axis)
                            .fold([0.0, 0.0], |[x, y], (&value, sign)| {
                                [
                                    x + f64::from(value) * sign[0],
                                    y + f64::from(value) * sign[1],
                                ]
                            });
                    json!({"token_id":id,"x":x,"y":y})
                })
                .collect::<Vec<_>>();
            reporter.append("embeddings", None, json!({"projection":"sha256_sign_v1","tokens":reporter.labels(&ids),"points":points,"embedding_width":shape.d_model}))?;
        }
        Work::Weights(path) => {
            let param = capture_weights(&model, &path, None, &device)?;
            reporter.append("weights", None, json!({"parameter":path,"shape":param.shape,"sampled_values":param.values.len(),"sampling":"row_major_prefix","histogram":histogram(&param.values)}))?;
        }
        Work::LoopDeltas(tokens, loops) => {
            let result = model.forward_with_diagnostics(input(&tokens, Some(loops), &device))?;
            let deltas = result.loop_deltas.into_iter().map(|delta| -> JobResult<Value> {
                Ok(json!({"iteration":delta.iteration,"relative_l2":values(delta.rel_l2_delta)?[0],"cosine":values(delta.cosine)?[0]}))
            }).collect::<JobResult<Vec<_>>>()?;
            reporter.append(
                "loop_deltas",
                None,
                json!({"loop_count":loops,"tokens":reporter.labels(&tokens),"deltas":deltas}),
            )?;
        }
    }
    device.sync()?;
    output.flush()?;
    check_running(&child)?;
    Ok(())
}

fn check_capture(layers: &[Layer], dims: &[usize]) -> io::Result<()> {
    if !(1..=MAX_LAYERS).contains(&layers.len())
        || dims
            .iter()
            .try_fold(layers.len(), |n, &d| n.checked_mul(d))
            .is_none_or(|n| n > MAX_CAPTURE)
    {
        return Err(invalid(
            "requested layers exceed the 8-layer or 512 Ki-element capture bound",
        ));
    }
    Ok(())
}

fn input(tokens: &[u16], loops: Option<u32>, device: &Device) -> ForwardInput {
    let t = tokens.len();
    ForwardInput {
        token_ids: Tensor::from_data(
            TensorData::new(
                tokens.iter().copied().map(i32::from).collect::<Vec<_>>(),
                [1, t],
            ),
            device,
        ),
        position_ids: Tensor::from_data(
            TensorData::new((0..t as i32).collect::<Vec<_>>(), [1, t]),
            device,
        ),
        attention_mask: Tensor::from_data(TensorData::new(vec![true; t * t], [1, 1, t, t]), device),
        loop_count: loops,
    }
}

fn values<const D: usize>(tensor: Tensor<D>) -> io::Result<Vec<f32>> {
    let data: Vec<f32> = tensor
        .cast(DType::F32)
        .into_data()
        .try_into_vec()
        .map_err(|error| io::Error::other(format!("capture readback: {error}")))?;
    if data.iter().any(|x| !x.is_finite()) {
        return Err(invalid("inspection returned nonfinite data"));
    }
    Ok(data)
}

struct Reporter<'a> {
    log: &'a mut JsonlLog,
    child: &'a ChildContext,
    source: &'a Source,
    clock: EventClock,
}

impl Reporter<'_> {
    fn append(&mut self, kind: &str, layer: Option<LogicalLayer>, data: Value) -> JobResult {
        check_running(self.child)?;
        self.log.append(EventKind::Inspect, &InspectPayload {
            kind: kind.into(),
            logical_layer: layer.map(|x| format!("{}:{}", x.physical_block, x.iteration)),
            iteration: layer.map(|x| x.iteration),
            summary: json!({"checkpoint_id":self.source.record.id,"checkpoint_digest":self.source.digest,
                "tokenizer_digest":self.source.manifest.metadata.data.tokenizer,
                "physical_block":layer.map(|x| x.physical_block),"data":data}),
        }, &self.clock)?;
        Ok(())
    }

    fn labels(&self, tokens: &[u16]) -> Vec<Value> {
        tokens
            .iter()
            .copied()
            .map(|id| {
                let tokenizer = &self.source.tokenizer;
                let text = lillm_data::tokenizer::SpecialToken::from_id(id)
                    .map(|special| tokenizer.specials().get(special).into())
                    .unwrap_or_else(|| {
                        String::from_utf8_lossy(tokenizer.token_bytes(id).unwrap_or_default())
                    });
                json!({"token_id":id,"text":text})
            })
            .collect()
    }
}

struct WeightCapture {
    values: Vec<f32>,
    shape: Vec<usize>,
}

fn capture_weights(
    model: &Model,
    name: &str,
    rows: Option<&[u16]>,
    device: &Device,
) -> JobResult<WeightCapture> {
    struct Visitor<'a> {
        path: String,
        name: &'a str,
        rows: Option<&'a [u16]>,
        device: &'a Device,
        result: Option<io::Result<WeightCapture>>,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn enter_module(&mut self, name: &str, _: &str) {
            if !self.path.is_empty() {
                self.path.push('.');
            }
            self.path.push_str(name);
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.truncate(self.path.rfind('.').unwrap_or(0));
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if self.path != self.name {
                return;
            }
            let tensor = param.val();
            let shape = tensor.dims();
            let data = match self.rows {
                Some(ids) if D == 2 => {
                    let indices: Tensor<1, Int> = Tensor::from_data(
                        TensorData::new(
                            ids.iter().copied().map(i32::from).collect::<Vec<_>>(),
                            [ids.len()],
                        ),
                        self.device,
                    );
                    values(tensor.reshape([shape[0], shape[1]]).select(0, indices))
                }
                Some(_) => Err(invalid("embedding parameter must be a matrix")),
                None => {
                    let n = shape.iter().product::<usize>();
                    values(tensor.reshape([n]).slice(0..n.min(MAX_WEIGHT_SAMPLES)))
                }
            };
            self.result = Some(data.map(|values| WeightCapture {
                values,
                shape: shape.to_vec(),
            }));
        }
    }
    let mut visitor = Visitor {
        path: String::new(),
        name,
        rows,
        device,
        result: None,
    };
    model.visit(&mut visitor);
    Ok(visitor
        .result
        .ok_or_else(|| invalid(format!("unknown model parameter {name}")))??)
}

// A fixed sign map per column gives a reproducible 2D linear projection;
// neither the sampled token set nor a process-global RNG alters its axes.
fn projection_axes(width: usize) -> Vec<[f64; 2]> {
    let scale = (width as f64).sqrt().recip();
    (0..width)
        .map(|column| {
            let digest = Sha256Digest::of(&(column as u64).to_le_bytes()).to_string();
            let byte = digest.as_bytes()[0];
            [
                if byte & 1 == 0 { scale } else { -scale },
                if byte & 2 == 0 { scale } else { -scale },
            ]
        })
        .collect()
}

fn histogram(values: &[f32]) -> Value {
    let min = f64::from(values.iter().copied().fold(f32::INFINITY, f32::min));
    let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mut counts = [0_u64; 32];
    if min == max {
        counts[0] = values.len() as u64;
    } else {
        for &value in values {
            let bin = ((f64::from(value) - min) / (max - min) * counts.len() as f64) as usize;
            counts[bin.min(counts.len() - 1)] += 1;
        }
    }
    json!({"min":min,"max":max,"counts":counts})
}
