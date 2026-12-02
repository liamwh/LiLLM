use std::net::SocketAddr;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use lillm_registry::JobKind;
use lillm_registry::specs::DeviceSelection;
use lillm_telemetry::units::MicroEuros;
use uuid::Uuid;

#[derive(Parser)]
#[command(version, about = "LiLLM: local language-model research laboratory")]
pub struct Cli {
    /// Existing application home (default: LILLM_HOME or XDG state directory).
    #[arg(long, global = true)]
    pub home: Option<PathBuf>,
    /// Emit compact JSON; diagnostics always go to stderr.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Create a private data root and apply durable SQLite migrations.
    Init,
    /// Inspect local capabilities without launching a model or worker.
    Doctor,
    /// Write the server's OpenAPI document.
    Openapi {
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Serve the API and optional built Studio locally.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        /// Directory produced by the Studio static build.
        #[arg(long)]
        studio: Option<PathBuf>,
        /// Repeat for each owner-controlled private authority.
        #[arg(long)]
        allowed_host: Vec<String>,
        /// Identity recorded on owner ledger actions. Omit to disable mutations.
        #[arg(long)]
        owner: Option<String>,
    },
    /// Run the independent budget-gated supervisor.
    Worker {
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
    },
    #[command(hide = true)]
    WorkerChild,
    /// Submit an explicit versioned job envelope stored in a local JSON file.
    Submit {
        file: PathBuf,
        #[arg(long)]
        wait: bool,
    },
    /// Inspect or cancel durable requests.
    #[command(subcommand)]
    Job(Job),
    /// Import, prepare and inspect datasets.
    #[command(subcommand)]
    Data(Data),
    /// Train, inspect and use a persisted tokenizer.
    #[command(subcommand)]
    Tokenizer(Tokenizer),
    /// Inspect configurations and publish portable checkpoints.
    #[command(subcommand)]
    Model(Model),
    /// Submit or validate a run recipe.
    #[command(subcommand)]
    Train(Train),
    /// Inspect and control a registered run.
    #[command(subcommand)]
    Run(Run),
    /// Export versioned typed Parquet run metrics.
    #[command(subcommand)]
    Metrics(Metrics),
    /// Inspect electricity accounting and export its audit history.
    #[command(subcommand)]
    Energy(Energy),
    /// Submit a bounded framework qualification suite.
    Qualify {
        #[arg(long = "suite")]
        suites: Vec<String>,
        /// Verify the native training head with `--suite checkpoint`.
        #[arg(long)]
        run: Option<Uuid>,
        #[command(flatten)]
        submission: Submission,
    },
    /// Validate or submit a throughput run recipe.
    Benchmark {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        submission: Submission,
    },
    /// Evaluate a checkpoint on a frozen split.
    Eval {
        #[arg(long)]
        checkpoint: Uuid,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        run: Option<Uuid>,
        #[command(flatten)]
        submission: Submission,
    },
    /// Quantise a checkpoint to a separate native packed artefact.
    Quantise {
        #[arg(long)]
        checkpoint: Uuid,
        #[arg(long, value_parser = clap::value_parser!(u8).range(4..=8))]
        bits: u8,
        #[command(flatten)]
        submission: Submission,
    },
    /// Queue a prompt continuation with fixed sampling settings.
    Generate(Box<Generate>),
    /// Inspect a registered experiment or compare its actual runs.
    #[command(subcommand)]
    Experiment(Experiment),
    /// Fit, score or sample a persisted statistical n-gram baseline.
    #[command(subcommand)]
    Statistical(Statistical),
}

#[derive(Clone, Copy, ValueEnum)]
pub enum BaselineOrder {
    Unigram,
    Bigram,
    Trigram,
}

#[derive(Clone, Copy, Default, ValueEnum)]
pub enum HeldOut {
    #[default]
    Validation,
    Test,
}

#[derive(Subcommand)]
pub enum Statistical {
    Fit {
        #[arg(long)]
        dataset: Uuid,
        #[arg(long)]
        tokenizer: Uuid,
        #[arg(long, value_enum)]
        order: BaselineOrder,
        #[arg(long, default_value_t = 1.0)]
        alpha: f64,
        #[arg(long, default_value = "1")]
        rows: NonZeroU64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "1")]
        epochs: NonZeroUsize,
        /// Reuse this pretraining run's selected train split and sampler.
        #[arg(long)]
        comparator: Option<Uuid>,
        #[arg(long, default_value = "1000000")]
        max_valid_tokens: NonZeroU64,
        #[arg(long, default_value = "4096")]
        max_batches: NonZeroU64,
        #[arg(long, default_value = "60000")]
        max_elapsed_ms: NonZeroU64,
        #[arg(long, default_value = "250000")]
        max_entries: NonZeroU64,
        #[command(flatten)]
        submission: Submission,
    },
    Evaluate {
        model: Uuid,
        #[arg(long, value_enum, default_value = "validation")]
        split: HeldOut,
        #[arg(long, default_value = "128")]
        max_batches: NonZeroU64,
        #[arg(long)]
        compare_checkpoint: Option<Uuid>,
        #[command(flatten)]
        submission: Submission,
    },
    Generate {
        model: Uuid,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        sample: bool,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "32")]
        max_new_tokens: NonZeroUsize,
        #[command(flatten)]
        submission: Submission,
    },
    Show {
        model: Uuid,
    },
    List,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum DeviceArg {
    #[default]
    Cpu,
    Cuda,
}

impl From<DeviceArg> for DeviceSelection {
    fn from(device: DeviceArg) -> Self {
        match device {
            DeviceArg::Cpu => Self::Cpu,
            DeviceArg::Cuda => Self::Cuda,
        }
    }
}

#[derive(Args, Default)]
pub struct Submission {
    #[arg(long, value_enum, default_value_t)]
    pub device: DeviceArg,
    /// Owner-approved maximum cost, decimal euros with up to six places.
    #[arg(long, value_parser = euro_cap)]
    pub max_cost_eur: Option<MicroEuros>,
    /// Key that returns an existing job rather than submitting it twice.
    #[arg(long)]
    pub idempotency_key: Option<String>,
    /// Wait for a terminal outcome; interrupting this wait never cancels the job.
    #[arg(long)]
    pub wait: bool,
}

fn euro_cap(raw: &str) -> Result<MicroEuros, &'static str> {
    const ERROR: &str = "expected non-negative decimal euros with up to six fractional digits";
    let (whole, fraction) = raw.split_once('.').unwrap_or((raw, ""));
    if whole.is_empty()
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || fraction.len() > 6
        || !fraction.bytes().all(|b| b.is_ascii_digit())
        || raw.ends_with('.')
    {
        return Err(ERROR);
    }
    let whole = whole.parse::<i64>().map_err(|_| ERROR)?;
    let fraction_units = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<i64>().map_err(|_| ERROR)? * 10_i64.pow(6 - fraction.len() as u32)
    };
    let units = whole
        .checked_mul(1_000_000)
        .and_then(|n| n.checked_add(fraction_units))
        .ok_or(ERROR)?;
    MicroEuros::new(units).map_err(|_| ERROR)
}

#[derive(Subcommand)]
pub enum Job {
    Status {
        id: Uuid,
    },
    Wait {
        id: Uuid,
    },
    /// Read the committed JSONL events from the job's latest attempt.
    Logs {
        id: Uuid,
        #[arg(long, value_enum, default_value_t)]
        stream: LogStream,
    },
    Cancel {
        id: Uuid,
    },
    List,
}

#[derive(Clone, Copy, Default, ValueEnum)]
pub enum LogStream {
    #[default]
    Metrics,
    Hardware,
    Samples,
}

impl From<LogStream> for lillm_telemetry::events::StreamKind {
    fn from(stream: LogStream) -> Self {
        match stream {
            LogStream::Metrics => Self::Metrics,
            LogStream::Hardware => Self::Hardware,
            LogStream::Samples => Self::Samples,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Source {
    Fixture,
    Tinystories,
}

#[derive(Subcommand)]
pub enum Data {
    Download {
        #[arg(long, value_enum)]
        source: Source,
        /// Must match the pinned TinyStories revision when supplied.
        #[arg(long)]
        revision: Option<String>,
        #[arg(long)]
        max_bytes: Option<u64>,
        #[command(flatten)]
        submission: Submission,
    },
    Prepare {
        #[arg(long)]
        dataset: Uuid,
        #[arg(long)]
        tokenizer: Uuid,
        #[arg(long, default_value_t = 128)]
        seq_len: u32,
        /// Reject rather than truncate any document above this token count, including BOS/EOS.
        #[arg(long, default_value_t = 32_768)]
        max_doc_tokens: u32,
        #[arg(long)]
        max_documents: Option<u64>,
        /// Fit difficulty buckets on the eligible training documents only.
        #[arg(long)]
        difficulty_buckets: Option<std::num::NonZeroU8>,
        #[command(flatten)]
        submission: Submission,
    },
    Inspect {
        id: Uuid,
        /// Include the prepared splits for this registered tokenizer.
        #[arg(long)]
        tokenizer: Option<Uuid>,
        /// Read the frozen train-only difficulty fit at this bucket count.
        #[arg(long, requires = "tokenizer")]
        difficulty_buckets: Option<std::num::NonZeroU8>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Profile {
    LillmDefault,
    Qwen2,
}

#[derive(Subcommand)]
pub enum Tokenizer {
    Train {
        #[arg(long)]
        dataset: Uuid,
        #[arg(long, default_value_t = 4096)]
        vocab_size: u32,
        #[arg(long, value_enum, default_value = "lillm-default")]
        profile: Profile,
        #[arg(long)]
        max_documents: Option<u64>,
        #[command(flatten)]
        submission: Submission,
    },
    Encode {
        #[arg(long)]
        tokenizer: Uuid,
        #[arg(long)]
        text: String,
    },
    Decode {
        #[arg(long)]
        tokenizer: Uuid,
        #[arg(long, value_delimiter = ',', num_args = 1..)]
        ids: Vec<u16>,
        /// Render explicit role/sequence tokens rather than rejecting them.
        #[arg(long)]
        allow_special: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    Safetensors,
    Onnx,
    Gguf,
}
#[derive(Clone, Copy, ValueEnum)]
pub enum Dtype {
    F32,
    Bf16,
}
#[derive(Clone, Copy, ValueEnum)]
pub enum Gguf {
    None,
    #[value(name = "q8_0")]
    Q8,
    #[value(name = "q4_k_m")]
    Q4,
}
#[derive(Subcommand)]
pub enum Model {
    Inspect {
        #[arg(long)]
        config: PathBuf,
    },
    Export {
        #[arg(long)]
        checkpoint: Uuid,
        #[arg(long, value_enum)]
        format: Format,
        #[arg(long, value_enum, default_value = "f32")]
        dtype: Dtype,
        #[arg(long)]
        loops: Option<u32>,
        #[arg(long, value_enum)]
        quantisation: Option<Gguf>,
        /// Select the detached EMA state at this checkpoint.
        #[arg(long, conflicts_with = "average_with")]
        ema: bool,
        /// Earlier verified ancestors, oldest first; `--checkpoint` is the final source.
        #[arg(long, value_delimiter = ',')]
        average_with: Vec<Uuid>,
        /// Optional nonnegative coefficients in oldest-first source order.
        #[arg(long, value_delimiter = ',', requires = "average_with")]
        average_weights: Option<Vec<f64>>,
        #[command(flatten)]
        submission: Submission,
    },
    ValidateExport {
        #[arg(long)]
        export: Uuid,
    },
}

#[derive(Args)]
pub struct Stage {
    #[arg(long)]
    pub config: PathBuf,
    /// Existing draft run of this stage.
    #[arg(long)]
    pub run: Uuid,
    #[command(flatten)]
    pub submission: Submission,
}
#[derive(Subcommand)]
pub enum Train {
    Pretrain {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        run: Option<Uuid>,
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        submission: Submission,
    },
    Sft(Stage),
    Lora(Stage),
    Dpo(Stage),
    Grpo(Stage),
    Distill(Stage),
}

#[derive(Clone, Copy, ValueEnum)]
pub enum PostTrainingStage {
    Sft,
    Lora,
    Dpo,
    Grpo,
    Distill,
}

impl From<PostTrainingStage> for JobKind {
    fn from(stage: PostTrainingStage) -> Self {
        match stage {
            PostTrainingStage::Sft => Self::Sft,
            PostTrainingStage::Lora => Self::Lora,
            PostTrainingStage::Dpo => Self::Dpo,
            PostTrainingStage::Grpo => Self::Grpo,
            PostTrainingStage::Distill => Self::Distill,
        }
    }
}

#[derive(Subcommand)]
pub enum Run {
    /// Validate and register an immutable pretraining recipe without starting compute.
    Create {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        dataset: Uuid,
        #[arg(long)]
        tokenizer: Uuid,
        /// Bind this run to a frozen experiment candidate.
        #[arg(long)]
        experiment: Option<Uuid>,
    },
    /// Register a CPU post-training branch from a verified checkpoint.
    CreateStage {
        #[arg(long, value_enum)]
        stage: PostTrainingStage,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        checkpoint: Uuid,
    },
    Status {
        id: Uuid,
    },
    /// Report whole-job active time and goodput for this training run.
    Goodput {
        id: Uuid,
    },
    Logs {
        id: Uuid,
        #[arg(long)]
        attempt: Uuid,
    },
    Cancel {
        id: Uuid,
    },
    Resume {
        id: Uuid,
        #[command(flatten)]
        submission: Submission,
    },
}
#[derive(Subcommand)]
pub enum Metrics {
    Export {
        #[arg(
            long,
            value_delimiter = ',',
            required_unless_present = "all",
            conflicts_with = "all"
        )]
        run: Vec<Uuid>,
        #[arg(long)]
        all: bool,
        #[arg(long, default_value = "parquet", value_parser = ["parquet"])]
        format: String,
        #[command(flatten)]
        submission: Submission,
    },
}
#[derive(Subcommand)]
pub enum Energy {
    Status,
    Report,
}

#[derive(Args)]
pub struct Generate {
    #[arg(long)]
    pub checkpoint: Uuid,
    #[arg(long)]
    pub prompt: String,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    #[arg(long)]
    pub loops: Option<u32>,
    #[arg(long, default_value_t = 32)]
    pub max_new_tokens: usize,
    /// Stochastic sampler temperature. Omit for greedy.
    #[arg(long)]
    pub temperature: Option<f32>,
    #[arg(long, requires = "temperature")]
    pub top_k: Option<usize>,
    #[arg(long, requires = "temperature")]
    pub top_p: Option<f64>,
    #[arg(long, default_value_t = 1.0)]
    pub repetition_penalty: f32,
    #[arg(long, default_value_t = 64)]
    pub repetition_window: usize,
    /// Comparison checkpoints, using exactly the same prompt and seed.
    #[arg(long, value_delimiter = ',')]
    pub compare_with: Vec<Uuid>,
    /// Explicit full-prefix reference mode instead of a KV cache.
    #[arg(long)]
    pub full_prefix: bool,
    #[arg(long, default_value_t = 128 * 1024 * 1024)]
    pub max_cache_bytes: usize,
    #[command(flatten)]
    pub submission: Submission,
}

#[derive(Subcommand)]
pub enum Experiment {
    /// Validate or register an immutable JSON experiment plan without launching work.
    Create {
        plan: PathBuf,
        #[arg(long)]
        dry_run: bool,
    },
    /// Validate or register a bounded weight-averaging or statistical evaluation plan.
    EvaluationCreate {
        plan: PathBuf,
        #[arg(long)]
        dry_run: bool,
    },
    /// Replay the exact proposed job envelopes from a frozen evaluation plan.
    EvaluationPlan {
        id: Uuid,
    },
    Plan {
        id: Uuid,
    },
    /// Show realised fixed TPP at a verified checkpoint.
    FixedTpp {
        run: Uuid,
        #[arg(long)]
        checkpoint: Option<Uuid>,
    },
    /// Score pinned runs against their experiment's frozen screening policy.
    Screen {
        id: Uuid,
        /// JSON array of {run_id, checkpoint_id?} objects, one per candidate.
        #[arg(long)]
        runs: PathBuf,
    },
    /// Compare terminal validation against a frozen measured-energy target.
    EnergyMatch {
        id: Uuid,
        /// JSON with baseline/candidate run IDs and optional explicit checkpoint pins.
        runs: PathBuf,
    },
    /// Record a deliberate choice from pinned screening evidence. Does not launch work.
    Select {
        id: Uuid,
        decision: PathBuf,
        #[arg(long)]
        owner: String,
    },
    /// Read prior owner choices without rereading mutable run heads.
    Selections {
        id: Uuid,
    },
    /// List an experiment's runs, or compare the committed validation of two runs.
    Compare {
        #[arg(required_unless_present = "baseline")]
        id: Option<Uuid>,
        /// Baseline run for a matched-quality comparison.
        #[arg(long, conflicts_with = "id", requires_all = ["candidate", "threshold_bpb"])]
        baseline: Option<Uuid>,
        /// Candidate run for a matched-quality comparison.
        #[arg(long, requires = "baseline")]
        candidate: Option<Uuid>,
        /// Replay using this baseline checkpoint instead of the current head.
        #[arg(long, requires = "baseline")]
        baseline_head: Option<Uuid>,
        /// Replay using this candidate checkpoint instead of the current head.
        #[arg(long, requires = "candidate")]
        candidate_head: Option<Uuid>,
        /// Predeclared score on the common validation bytes. Lower is better.
        #[arg(long, requires = "baseline")]
        threshold_bpb: Option<f64>,
        /// Use linear interpolation within the first adjacent known bracket.
        #[arg(long, requires = "baseline")]
        linear: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euro_cap_does_not_round_or_accept_overflow() {
        assert_eq!(
            euro_cap("12.000001").map(MicroEuros::get),
            Ok(12_000_001),
            "exact micro-euros"
        );
        for invalid in ["1e-4", "-0.1", "1.0000001", "1.", ".5", "9223372036855"] {
            assert!(
                euro_cap(invalid).is_err(),
                "reject invalid or out-of-range {invalid}"
            );
        }
    }
}
