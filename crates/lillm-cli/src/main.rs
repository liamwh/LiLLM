//! The `lillm` command line interface: typed commands over the shared registry,
//! ledger, training, inference and control-plane libraries.

#![forbid(unsafe_code)]

mod args;
mod data_jobs;
mod inference_jobs;
mod statistical_command;
mod train_jobs;
mod weight_selection;

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use color_eyre::eyre::{Result, WrapErr, bail, eyre};
use lillm_core::{
    config::ModelConfig,
    registry::{count_trainable_parameters, count_unique_parameters, ngram_cost, parameter_layout},
};
use lillm_data::tokenizer::BpeTokenizer;
use lillm_inference::{
    generation::{GenerationConfig, PrefixMode},
    sampling::{SamplingConfig, SamplingMode},
};
use lillm_registry::specs::{
    DatasetSource, ExportDtype, GgufQuantisation, JobEnvelope, JobSpec, ModelFormat,
    PretokenizerProfileName,
};
use lillm_registry::{Db, JobFilter, JobKind, JobRecord, JobStatus, Page};
use lillm_server::{ServerConfig, admit_job};
use lillm_telemetry::events::{StreamId, StreamKind};
use lillm_telemetry::ledger::{Ledger, Owner};
use lillm_train::{
    config::TrainConfig,
    worker::{ChildContext, WorkerConfig, run_child, supervise},
};
use serde::Serialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use args::{
    Cli, Command, Data, DeviceArg, Dtype, Energy, Experiment, Format, Generate, Gguf, Job, Metrics,
    Model, Profile, Run, Source, Stage, Submission, Tokenizer, Train,
};

const DB_NAME: &str = "registry.sqlite3";
const MAX_INPUT_BYTES: u64 = 512 * 1024;
const PINNED_TINYSTORIES: &str = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64";

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = run(cli).await;
    if let Err(error) = result {
        let _reported = writeln!(io::stderr().lock(), "{error:#}");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

async fn run(cli: Cli) -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_ansi(false)
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init()
        .map_err(|error| eyre!("initialise diagnostics: {error}"))?;
    let compact = cli.json;
    let command = match cli.command {
        Command::Openapi { output } => {
            let document = lillm_server::openapi();
            if let Some(output) = output {
                let mut out = io::BufWriter::new(
                    std::fs::File::create(&output)
                        .wrap_err_with(|| format!("create {}", output.display()))?,
                );
                serde_json::to_writer_pretty(&mut out, &document)?;
                writeln!(out)?;
                out.flush()?;
            } else {
                print(&document, compact)?;
            }
            return Ok(());
        }
        Command::Model(Model::Inspect { config }) => {
            let model = ModelConfig::from_toml_str(&read_text(&config)?)?;
            return print_model(&model, compact);
        }
        Command::Train(Train::Pretrain {
            config,
            dry_run: true,
            submission,
            ..
        }) => {
            let config = read_text(&config)?
                .parse::<toml::Value>()?
                .try_into::<TrainConfig>()?;
            config.validate()?;
            check_device(&config, submission.device)?;
            return print(
                &json!({"dry_run": true, "config_digest": config.digest()?,
                "model_digest": config.model.digest(), "unique_parameters": count_unique_parameters(&config.model)?,
                "max_steps": config.limits.max_steps, "max_valid_tokens": config.limits.max_valid_tokens,
                "max_cost_micro_eur": submission.max_cost_eur, "energy_estimate": null}),
                compact,
            );
        }
        Command::Benchmark {
            config,
            dry_run: true,
            submission,
        } => {
            let plan =
                train_jobs::validate_benchmark(&read_text(&config)?, submission.device.into())
                    .map_err(|error| eyre!("validate benchmark: {error}"))?;
            return print(&plan, compact);
        }
        Command::WorkerChild => {
            return run_child(dispatch).await.map_err(Into::into);
        }
        other => other,
    };
    let home = if matches!(
        command,
        Command::Worker {
            device: DeviceArg::Cuda
        }
    ) {
        cuda_worker_home(cli.home, std::env::var_os("LILLM_HOME").map(PathBuf::from))?
    } else {
        resolve_home(cli.home)?
    };
    if matches!(command, Command::Init) {
        let home = init_home(&home)?;
        let (db, ledger) = open(&home).await?;
        let status = ledger.status().await?;
        return print(
            &json!({"home": home, "initialised": true, "ledger": status,
            "registered_workers": db.registry().list_workers(Page::default()).await?.len()}),
            compact,
        );
    }
    let home = home.canonicalize().wrap_err_with(|| {
        format!(
            "resolve LiLLM home {}; run lillm init first",
            home.display()
        )
    })?;
    if let Command::Serve {
        bind,
        studio,
        allowed_host,
        owner,
    } = command
    {
        let mut config = ServerConfig::local(bind, home);
        config.studio_dir = studio;
        if !allowed_host.is_empty() {
            config.allowed_hosts = allowed_host;
        }
        config.owner = owner;
        return lillm_server::serve(config, shutdown())
            .await
            .map_err(Into::into);
    }
    // Ordinary commands never create a new ledger by mistyping the project path.
    if !home.join(DB_NAME).is_file() {
        bail!("missing registry.sqlite3; run lillm init first");
    }
    let (db, ledger) = open(&home).await?;
    let registry = db.registry();
    match command {
        Command::Doctor => {
            let workers = registry.list_workers(Page::default()).await?;
            let approval = ledger.active_approval(jiff::Timestamp::now()).await?;
            print(
                &json!({"home": home, "database": "ready", "cpu_backend": "burn_flex", "cuda_compiled": cfg!(feature = "cuda"),
                "native_cuda_qualified": false, "workers": workers, "ledger": ledger.status().await?,
                "active_approval_id": approval.map(|approval| approval.id)}),
                compact,
            )
        }
        Command::Worker { device } => {
            let cuda = device == DeviceArg::Cuda;
            if cuda && !cfg!(feature = "cuda") {
                bail!("worker binary was built without CUDA support");
            }
            let mut child = std::process::Command::new(std::env::current_exe()?);
            child.arg("worker-child");
            let stop = CancellationToken::new();
            let signal_stop = stop.clone();
            let signal = tokio::spawn(async move {
                shutdown().await;
                signal_stop.cancel();
            });
            let config = WorkerConfig::new(home, child, cuda).with_job_kinds(job_kinds(cuda));
            let result = supervise(&db, &ledger, config, stop).await;
            signal.abort();
            result.map_err(Into::into)
        }
        Command::Submit { file, wait } => {
            let envelope = serde_json::from_str(&read_text(&file)?)?;
            send(&db, &ledger, envelope, wait, compact).await
        }
        Command::Job(Job::Status { id }) => print(&get_job(&db, id).await?, compact),
        Command::Job(Job::List) => print(
            &db.jobs()
                .list(JobFilter::default(), Page::default())
                .await?,
            compact,
        ),
        Command::Job(Job::Wait { id }) => wait_for(&db, id, compact).await,
        Command::Job(Job::Logs { id, stream }) => {
            let job = get_job(&db, id).await?;
            let attempt = job
                .result_json
                .as_ref()
                .and_then(|result| result.get("attempt_id"))
                .or_else(|| job.progress_json.get("attempt_id"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| eyre!("job {id} has no recorded attempt"))?
                .parse::<Uuid>()?;
            let (root, owner) = job.run_id.map_or(("jobs", id), |run| ("runs", run));
            print_log(&home, root, StreamId::new(owner, attempt, stream.into()))
        }
        Command::Job(Job::Cancel { id }) => print(
            &db.jobs().request_cancel(id, "cancelled from CLI").await?,
            compact,
        ),
        Command::Data(Data::Inspect {
            id,
            tokenizer,
            difficulty_buckets,
        }) => {
            let record = registry
                .get_dataset(id)
                .await?
                .ok_or_else(|| eyre!("dataset {id} not found"))?;
            if let Some(tokenizer) = tokenizer {
                let prepared = train_jobs::inspect_prepared(
                    &home,
                    &registry,
                    id,
                    tokenizer,
                    difficulty_buckets,
                )
                .await
                .map_err(|error| eyre!("inspect prepared dataset: {error}"))?;
                print(&json!({"dataset": record, "prepared": prepared}), compact)
            } else {
                print(&record, compact)
            }
        }
        Command::Data(Data::Download {
            source,
            revision,
            max_bytes,
            submission,
        }) => {
            if revision.is_some_and(|revision| {
                !matches!(source, Source::Tinystories) || revision != PINNED_TINYSTORIES
            }) {
                bail!(
                    "TinyStories is pinned at {PINNED_TINYSTORIES}; the fixture has no upstream revision"
                );
            }
            let source = match source {
                Source::Fixture => DatasetSource::Fixture,
                Source::Tinystories => DatasetSource::TinyStories,
            };
            submit(
                &db,
                &ledger,
                JobSpec::DownloadDataset { source, max_bytes },
                submission,
                compact,
            )
            .await
        }
        Command::Data(Data::Prepare {
            dataset,
            tokenizer,
            seq_len,
            max_doc_tokens,
            max_documents,
            difficulty_buckets,
            submission,
        }) => {
            submit(
                &db,
                &ledger,
                JobSpec::PrepareDataset {
                    dataset_id: dataset.to_string(),
                    tokenizer_id: tokenizer.to_string(),
                    seq_len,
                    max_doc_tokens,
                    max_documents,
                    difficulty_buckets,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Tokenizer(Tokenizer::Train {
            dataset,
            vocab_size,
            profile,
            max_documents,
            submission,
        }) => {
            let profile = match profile {
                Profile::LillmDefault => PretokenizerProfileName::LillmDefault,
                Profile::Qwen2 => PretokenizerProfileName::Qwen2,
            };
            submit(
                &db,
                &ledger,
                JobSpec::TrainTokenizer {
                    dataset_id: dataset.to_string(),
                    vocab_size,
                    profile,
                    max_documents,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Tokenizer(Tokenizer::Encode { tokenizer, text }) => {
            let encoder = load_tokenizer(&home, &db, tokenizer).await?;
            if text.len() as u64 > MAX_INPUT_BYTES {
                bail!("text exceeds the tokenizer input limit");
            }
            let ids = encoder.encode(&text);
            print(
                &json!({"ids": ids, "text_bytes": text.len(), "tokens": ids.len()}),
                compact,
            )
        }
        Command::Tokenizer(Tokenizer::Decode {
            tokenizer,
            ids,
            allow_special,
        }) => {
            let encoder = load_tokenizer(&home, &db, tokenizer).await?;
            if ids.len() > u16::MAX as usize {
                bail!("too many token IDs");
            }
            print(
                &json!({"text": encoder.decode(&ids, allow_special)?}),
                compact,
            )
        }
        Command::Model(Model::Export {
            checkpoint,
            format,
            dtype,
            loops,
            quantisation,
            ema,
            average_with,
            average_weights,
            submission,
        }) => {
            let format = match format {
                Format::Safetensors => ModelFormat::SafeTensors,
                Format::Onnx => ModelFormat::Onnx,
                Format::Gguf => ModelFormat::Gguf,
            };
            let dtype = match dtype {
                Dtype::F32 => ExportDtype::F32,
                Dtype::Bf16 => ExportDtype::Bf16,
            };
            let gguf_quantisation = quantisation.map(|q| match q {
                Gguf::None => GgufQuantisation::None,
                Gguf::Q8 => GgufQuantisation::Q8_0,
                Gguf::Q4 => GgufQuantisation::Q4KM,
            });
            let weights = if ema {
                Some(lillm_registry::specs::WeightSelection::Ema)
            } else if average_with.is_empty() {
                None
            } else {
                Some(lillm_registry::specs::WeightSelection::Tail {
                    earlier_checkpoints: average_with,
                    weights: average_weights,
                })
            };
            let export_id = request_id(&submission);
            submit(
                &db,
                &ledger,
                JobSpec::ExportModel {
                    export_id,
                    checkpoint_id: checkpoint,
                    format,
                    dtype,
                    loops,
                    gguf_quantisation,
                    weights,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Model(Model::ValidateExport { export }) => {
            let record = registry
                .get_export(export)
                .await?
                .ok_or_else(|| eyre!("export {export} not found"))?;
            inference_jobs::verify_published(&home, &record)
                .map_err(|error| eyre!("export {export} failed verification: {error}"))?;
            print(&record, compact)
        }
        Command::Train(Train::Pretrain {
            config,
            run,
            submission,
            ..
        }) => {
            let config_toml = read_text(&config)?;
            let recipe: TrainConfig = toml::from_str(&config_toml)?;
            recipe.validate()?;
            check_device(&recipe, submission.device)?;
            let run_id =
                run.ok_or_else(|| eyre!("a registered --run is required for pretraining"))?;
            submit(
                &db,
                &ledger,
                JobSpec::Pretrain {
                    run_id,
                    config_toml,
                    resume_checkpoint_id: None,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Train(stage) => {
            let (stage, kind) = match stage {
                Train::Sft(stage) => (stage, JobKind::Sft),
                Train::Lora(stage) => (stage, JobKind::Lora),
                Train::Dpo(stage) => (stage, JobKind::Dpo),
                Train::Grpo(stage) => (stage, JobKind::Grpo),
                Train::Distill(stage) => (stage, JobKind::Distill),
                Train::Pretrain { .. } => bail!("pretraining needs its own recipe"),
            };
            let Stage {
                config,
                run: run_id,
                submission,
            } = stage;
            let config_toml = read_text(&config)?;
            train_jobs::validate_stage(&config_toml, kind, submission.device.into())
                .map_err(|error| eyre!("validate post-training recipe: {error}"))?;
            submit(
                &db,
                &ledger,
                stage_spec(kind, run_id, config_toml, None)?,
                submission,
                compact,
            )
            .await
        }
        Command::Run(Run::Create {
            config,
            dataset,
            tokenizer,
            experiment,
        }) => {
            let record = train_jobs::create_pretrain_run(
                &home,
                &registry,
                read_text(&config)?,
                dataset,
                tokenizer,
                experiment,
            )
            .await
            .map_err(|error| eyre!("register pretraining recipe: {error}"))?;
            print(&record, compact)
        }
        Command::Run(Run::CreateStage {
            stage,
            config,
            checkpoint,
        }) => {
            let record = train_jobs::create_stage_run(
                &home,
                &registry,
                stage.into(),
                read_text(&config)?,
                checkpoint,
            )
            .await
            .map_err(|error| eyre!("register post-training recipe: {error}"))?;
            print(&record, compact)
        }
        Command::Run(Run::Status { id }) => print(
            &registry
                .get_run(id)
                .await?
                .ok_or_else(|| eyre!("run {id} not found"))?,
            compact,
        ),
        Command::Run(Run::Goodput { id }) => {
            print(&lillm_server::pretrain_goodput(&db, id).await?, compact)
        }
        Command::Run(Run::Logs { id, attempt }) => print_log(
            &home,
            "runs",
            StreamId::new(id, attempt, StreamKind::Metrics),
        ),
        Command::Run(Run::Cancel { id }) => {
            let jobs = db
                .jobs()
                .list(
                    JobFilter {
                        run_id: Some(id),
                        ..Default::default()
                    },
                    Page::new(Page::MAX_LIMIT, 0)?,
                )
                .await?;
            let mut cancelled = Vec::new();
            for job in jobs.into_iter().filter(|job| !job.status.is_finished()) {
                let status = db
                    .jobs()
                    .request_cancel(job.id, "run cancelled from CLI")
                    .await?;
                cancelled.push((job.id, status));
            }
            print(&cancelled, compact)
        }
        Command::Run(Run::Resume { id, submission }) => {
            let run = registry
                .get_run(id)
                .await?
                .ok_or_else(|| eyre!("run {id} not found"))?;
            let resume_checkpoint_id = run
                .last_checkpoint_id
                .ok_or_else(|| eyre!("run {id} has no checkpoint to resume"))?;
            let spec = if run.kind == JobKind::Pretrain {
                JobSpec::Pretrain {
                    run_id: id,
                    config_toml: run.config_toml,
                    resume_checkpoint_id: Some(resume_checkpoint_id),
                }
            } else {
                train_jobs::validate_stage(&run.config_toml, run.kind, submission.device.into())
                    .map_err(|error| eyre!("validate post-training recipe: {error}"))?;
                stage_spec(run.kind, id, run.config_toml, Some(resume_checkpoint_id))?
            };
            submit(&db, &ledger, spec, submission, compact).await
        }
        Command::Metrics(Metrics::Export {
            run,
            all,
            format: _,
            submission,
        }) => {
            let run_ids = if all {
                let runs = registry.list_runs(Page::new(65, 0)?).await?;
                if runs.len() > 64 {
                    bail!("select at most 64 explicit runs per metrics export");
                }
                runs.into_iter().map(|run| run.id).collect()
            } else {
                run
            };
            let export_id = request_id(&submission);
            submit(
                &db,
                &ledger,
                JobSpec::ExportMetrics { export_id, run_ids },
                submission,
                compact,
            )
            .await
        }
        Command::Energy(Energy::Status) => print(&ledger.status().await?, compact),
        Command::Energy(Energy::Report) => {
            if compact {
                print(&ledger.status().await?, true)
            } else {
                ledger
                    .export_csv(&mut io::stdout().lock())
                    .await
                    .map_err(Into::into)
            }
        }
        Command::Qualify {
            suites,
            run,
            submission,
        } => {
            submit(
                &db,
                &ledger,
                JobSpec::Qualify {
                    run_id: run,
                    suites,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Benchmark {
            config, submission, ..
        } => {
            let config_toml = read_text(&config)?;
            submit(
                &db,
                &ledger,
                JobSpec::Benchmark {
                    run_id: None,
                    config_toml,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Statistical(command) => {
            statistical_command::run(&db, &ledger, command, compact).await
        }
        Command::Eval {
            checkpoint,
            config,
            run,
            submission,
        } => {
            let config_toml = read_text(&config)?;
            train_jobs::validate_evaluation(&config_toml, submission.device.into()).map_err(
                |error| eyre!("invalid evaluation recipe {}: {error}", config.display()),
            )?;
            submit(
                &db,
                &ledger,
                JobSpec::Evaluate {
                    run_id: run,
                    checkpoint_id: checkpoint,
                    config_toml,
                },
                submission,
                compact,
            )
            .await
        }
        Command::Quantise {
            checkpoint,
            bits,
            submission,
        } => {
            let scheme = match bits {
                4 => "symmetric_int4",
                8 => "symmetric_int8",
                _ => bail!("bits must be 4 or 8"),
            };
            let export_id = request_id(&submission);
            submit(
                &db,
                &ledger,
                JobSpec::Quantise {
                    export_id,
                    checkpoint_id: checkpoint,
                    bits,
                    scheme: scheme.into(),
                },
                submission,
                compact,
            )
            .await
        }
        Command::Generate(request) => generate(&db, &ledger, *request, compact).await,
        Command::Experiment(Experiment::Create { plan, dry_run }) => {
            let plan = serde_json::from_str(&read_text(&plan)?)?;
            if dry_run {
                print(
                    &lillm_server::preview_experiment(&db, &ledger, plan).await?,
                    compact,
                )
            } else {
                print(
                    &lillm_server::register_experiment(&db, &ledger, plan).await?,
                    compact,
                )
            }
        }
        Command::Experiment(Experiment::EvaluationCreate { plan, dry_run }) => {
            let input = serde_json::from_str(&read_text(&plan)?)?;
            print(
                &lillm_server::evaluation_plan(&db, &ledger, &home, input, dry_run).await?,
                compact,
            )
        }
        Command::Experiment(Experiment::EvaluationPlan { id }) => {
            print(&lillm_server::load_evaluation_plan(&db, id).await?, compact)
        }
        Command::Experiment(Experiment::Plan { id }) => print(
            &registry
                .get_experiment(id)
                .await?
                .ok_or_else(|| eyre!("experiment {id} not found"))?,
            compact,
        ),
        Command::Experiment(Experiment::FixedTpp { run, checkpoint }) => print(
            &lillm_server::fixed_tpp_report(&db, run, checkpoint).await?,
            compact,
        ),
        Command::Experiment(Experiment::Screen { id, runs }) => {
            let runs = serde_json::from_str(&read_text(&runs)?)?;
            print(
                &lillm_server::screening_report(&db, &home, id, runs).await?,
                compact,
            )
        }
        Command::Experiment(Experiment::EnergyMatch { id, runs }) => {
            let query = serde_json::from_str(&read_text(&runs)?)?;
            print(
                &lillm_server::energy_match_report(&db, &home, id, query).await?,
                compact,
            )
        }
        Command::Experiment(Experiment::Select {
            id,
            decision,
            owner,
        }) => {
            let input = serde_json::from_str(&read_text(&decision)?)?;
            let owner = Owner::new(owner)?;
            print(
                &lillm_server::record_manual_selection(&db, &home, id, &owner, input).await?,
                compact,
            )
        }
        Command::Experiment(Experiment::Selections { id }) => print(
            &lillm_server::list_manual_selections(&db, id, Page::default()).await?,
            compact,
        ),
        Command::Experiment(Experiment::Compare {
            id: None,
            baseline: Some(baseline),
            candidate: Some(candidate),
            threshold_bpb: Some(threshold_bpb),
            baseline_head,
            candidate_head,
            linear,
        }) => {
            let query = lillm_server::ComparisonQuery {
                baseline,
                candidate,
                baseline_head,
                candidate_head,
                threshold_bpb,
                rule: if linear {
                    lillm_server::MatchRule::Linear
                } else {
                    lillm_server::MatchRule::Observed
                },
            };
            print(
                &lillm_server::compare_runs(&db, &home, query).await?,
                compact,
            )
        }
        Command::Experiment(Experiment::Compare { id: Some(id), .. }) => {
            let experiment = registry
                .get_experiment(id)
                .await?
                .ok_or_else(|| eyre!("experiment {id} not found"))?;
            let mut rows = Vec::new();
            let mut offset = 0;
            loop {
                let runs = registry
                    .list_runs(Page::new(Page::MAX_LIMIT, offset)?)
                    .await?;
                let len = runs.len() as u32;
                rows.extend(runs.into_iter().filter(|run| run.experiment_id == Some(id)));
                if len < Page::MAX_LIMIT {
                    break;
                }
                offset += u64::from(len);
            }
            print(&json!({"experiment": experiment, "runs": rows}), compact)
        }
        _ => bail!("command already handled"),
    }
}

fn resolve_home(cli: Option<PathBuf>) -> Result<PathBuf> {
    cli.or_else(|| std::env::var_os("LILLM_HOME").map(PathBuf::from))
        .or_else(|| {
            std::env::var_os("XDG_STATE_HOME").map(|root| PathBuf::from(root).join("lillm"))
        })
        .or_else(|| {
            std::env::var_os("HOME").map(|root| PathBuf::from(root).join(".local/state/lillm"))
        })
        .filter(|root| !root.as_os_str().is_empty())
        .ok_or_else(|| eyre!("set --home or LILLM_HOME"))
}

fn cuda_worker_home(explicit: Option<PathBuf>, configured: Option<PathBuf>) -> Result<PathBuf> {
    let configured = configured
        .filter(|path| path.is_absolute())
        .ok_or_else(|| eyre!("set LILLM_HOME to the existing absolute shared LiLLM state directory before starting a CUDA worker"))?;
    let home = configured.canonicalize().wrap_err_with(|| {
        format!(
            "cannot resolve configured LiLLM state directory {}",
            configured.display()
        )
    })?;
    if let Some(explicit) = explicit
        && explicit.canonicalize()? != home
    {
        bail!("--home must resolve to LILLM_HOME for a CUDA worker");
    }
    Ok(home)
}

fn init_home(path: &Path) -> Result<PathBuf> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;
    let home = path.canonicalize()?;
    for child in [
        "datasets",
        "tokenizers",
        "runs",
        "jobs",
        "checkpoints",
        "exports",
        "locks",
    ] {
        builder.create(home.join(child))?;
    }
    Ok(home)
}

async fn open(home: &Path) -> Result<(Db, Ledger)> {
    let path = home.join(DB_NAME);
    let db = Db::open(&path).await?;
    let ledger = Ledger::open(&path).await?;
    Ok((db, ledger))
}

async fn shutdown() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
        return;
    }
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::error!(%error, "could not listen for shutdown");
    }
}

fn read_text(path: &Path) -> Result<String> {
    let mut text = String::new();
    std::fs::File::open(path)
        .wrap_err_with(|| format!("open {}", path.display()))?
        .take(MAX_INPUT_BYTES + 1)
        .read_to_string(&mut text)?;
    if text.len() as u64 > MAX_INPUT_BYTES {
        bail!("input {} exceeds 512 KiB", path.display());
    }
    Ok(text)
}

fn print(value: &impl Serialize, compact: bool) -> Result<()> {
    let mut out = io::stdout().lock();
    if compact {
        serde_json::to_writer(&mut out, value)?;
    } else {
        serde_json::to_writer_pretty(&mut out, value)?;
    }
    writeln!(out)?;
    Ok(())
}

fn print_log(home: &Path, root: &str, stream: StreamId) -> Result<()> {
    let dir = home
        .join(root)
        .join(stream.run_id.to_string())
        .join("attempts")
        .join(stream.attempt_id.to_string());
    let reader = lillm_telemetry::jsonl::EventReader::open_stream(stream.path_in(&dir), stream)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for event in reader.iter() {
        serde_json::to_writer(&mut out, &event?)?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

fn print_model(model: &ModelConfig, compact: bool) -> Result<()> {
    let groups = parameter_layout(model)?.into_iter().map(|parameter| json!({
        "name": parameter.name, "aliases": parameter.aliases, "shape": parameter.shape, "count": parameter.count,
    })).collect::<Vec<_>>();
    print(
        &json!({"config": model, "digest": model.digest(), "unique_parameters": count_unique_parameters(model)?,
        "trainable_parameters": count_trainable_parameters(model)?, "ngram_cost": ngram_cost(model)?,
        "logical_depth": lillm_core::registry::logical_depth(model), "parameters": groups}),
        compact,
    )
}

fn check_device(recipe: &TrainConfig, device: DeviceArg) -> Result<()> {
    let cuda = matches!(
        recipe.device,
        lillm_train::config::DeviceConfig::Cuda { .. }
    );
    if cuda != (device == DeviceArg::Cuda) {
        bail!("requested device and training recipe disagree");
    }
    Ok(())
}

async fn load_tokenizer(home: &Path, db: &Db, id: Uuid) -> Result<BpeTokenizer> {
    if db.registry().get_tokenizer(id).await?.is_none() {
        bail!("tokenizer {id} not found");
    }
    BpeTokenizer::load(home.join("tokenizers").join(id.to_string())).map_err(Into::into)
}

// Derive a stable operation ID from an explicit retry key; do not generate a
// different payload on a retry. The key is included in admission comparisons.
fn request_id(submission: &Submission) -> Uuid {
    match &submission.idempotency_key {
        None => Uuid::now_v7(),
        Some(key) => {
            let digest = lillm_train::config::Sha256Digest::of(key.as_bytes()).to_string();
            Uuid::parse_str(&digest[..32]).unwrap_or_else(|_| Uuid::now_v7())
        }
    }
}

async fn submit(
    db: &Db,
    ledger: &Ledger,
    spec: JobSpec,
    options: Submission,
    compact: bool,
) -> Result<()> {
    let mut envelope = JobEnvelope::new(spec, options.device.into(), options.max_cost_eur);
    envelope.idempotency_key = options.idempotency_key;
    send(db, ledger, envelope, options.wait, compact).await
}

async fn send(
    db: &Db,
    ledger: &Ledger,
    mut envelope: JobEnvelope,
    wait: bool,
    compact: bool,
) -> Result<()> {
    if envelope.idempotency_key.is_none() {
        envelope.idempotency_key = Some(Uuid::now_v7().to_string());
    }
    envelope.validate()?;
    let record = admit_job(db, ledger, envelope).await?;
    if wait {
        wait_for(db, record.id, compact).await
    } else {
        print(&record, compact)
    }
}

async fn get_job(db: &Db, id: Uuid) -> Result<JobRecord> {
    db.jobs()
        .get(id)
        .await?
        .ok_or_else(|| eyre!("job {id} not found"))
}

async fn wait_for(db: &Db, id: Uuid, compact: bool) -> Result<()> {
    loop {
        let job = get_job(db, id).await?;
        if job.status.is_finished()
            || matches!(job.status, JobStatus::Interrupted | JobStatus::Reconciling)
        {
            print(&job, compact)?;
            if job.status != JobStatus::Completed {
                bail!("job {id} ended this wait in state {:?}", job.status);
            }
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

fn stage_spec(
    kind: JobKind,
    run_id: Uuid,
    config_toml: String,
    resume_checkpoint_id: Option<Uuid>,
) -> Result<JobSpec> {
    Ok(match kind {
        JobKind::Sft => JobSpec::Sft {
            run_id,
            config_toml,
            resume_checkpoint_id,
        },
        JobKind::Lora => JobSpec::Lora {
            run_id,
            config_toml,
            resume_checkpoint_id,
        },
        JobKind::Dpo => JobSpec::Dpo {
            run_id,
            config_toml,
            resume_checkpoint_id,
        },
        JobKind::Grpo => JobSpec::Grpo {
            run_id,
            config_toml,
            resume_checkpoint_id,
        },
        JobKind::Distill => JobSpec::Distill {
            run_id,
            config_toml,
            resume_checkpoint_id,
        },
        other => bail!(
            "{} has no post-training worker implementation",
            other.as_str()
        ),
    })
}

async fn generate(db: &Db, ledger: &Ledger, request: Generate, compact: bool) -> Result<()> {
    let selection = request
        .temperature
        .map_or(SamplingMode::Greedy, |temperature| {
            SamplingMode::Stochastic {
                temperature,
                top_k: request.top_k,
                top_p: request.top_p,
            }
        });
    let config = GenerationConfig {
        max_new_tokens: request.max_new_tokens,
        report_candidates: 8,
        loop_count: request.loops,
        prefix: if request.full_prefix {
            PrefixMode::Full
        } else {
            PrefixMode::Cached {
                max_cache_bytes: request.max_cache_bytes,
            }
        },
        sampling: SamplingConfig {
            selection,
            seed: request.seed,
            repetition_penalty: request.repetition_penalty,
            repetition_window: request.repetition_window,
        },
    };
    lillm_inference::sampling::Sampler::new(config.sampling)?;
    let session_id = request_id(&request.submission);
    submit(
        db,
        ledger,
        JobSpec::Generate {
            session_id,
            checkpoint_id: request.checkpoint,
            prompt: request.prompt,
            generation_json: serde_json::to_value(config)?,
            loops: request.loops,
            compare_with: request.compare_with,
        },
        request.submission,
        compact,
    )
    .await
}

fn job_kinds(cuda: bool) -> Vec<JobKind> {
    if cuda {
        inference_jobs::KINDS
            .iter()
            .copied()
            .filter(|kind| matches!(kind, JobKind::Generate | JobKind::Inspect))
            .collect()
    } else {
        [data_jobs::KINDS, train_jobs::KINDS, inference_jobs::KINDS].concat()
    }
}

type ChildResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

async fn dispatch(context: ChildContext) -> ChildResult {
    use JobSpec::*;
    match context.envelope().spec {
        DownloadDataset { .. } => data_jobs::download_dataset(context).await,
        PrepareDataset { .. } => data_jobs::prepare_dataset(context).await,
        TrainTokenizer { .. } => data_jobs::train_tokenizer(context).await,
        ExportMetrics { .. } => data_jobs::export_metrics(context).await,
        Generate { .. } => inference_jobs::generate(context).await,
        Inspect { .. } => inference_jobs::inspect(context).await,
        ExportModel { .. } => inference_jobs::export_model(context).await,
        Quantise { .. } => inference_jobs::quantise(context).await,
        _ => train_jobs::dispatch(context).await,
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn cuda_worker_requires_the_configured_shared_state_directory() -> Result<()> {
        let configured = tempfile::tempdir()?;
        let distinct = tempfile::tempdir()?;
        let alias = distinct.path().join("alias");
        std::os::unix::fs::symlink(configured.path(), &alias)?;
        assert!(
            cuda_worker_home(Some(configured.path().into()), None).is_err(),
            "an override cannot replace the shared configuration"
        );
        assert!(
            cuda_worker_home(None, Some("relative".into())).is_err(),
            "the bootstrap wrapper does not accept a relative state directory either"
        );
        assert!(
            cuda_worker_home(Some(distinct.path().into()), Some(configured.path().into())).is_err(),
            "separate roots would give the worker a different lease and ledger"
        );
        assert_eq!(
            cuda_worker_home(Some(alias), Some(configured.path().into()))?,
            configured.path().canonicalize()?,
            "aliases of the same configured root share one lease"
        );
        Ok(())
    }
}
