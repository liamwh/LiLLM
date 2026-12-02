//! Local REST and SSE control plane. The independent worker owns execution.

#![forbid(unsafe_code)]

mod comparison;
mod energy;
mod errors;
mod events;
mod files;
mod goodput;
mod guard;
mod jobs;
mod records;
mod resources;
mod statistical;
mod wire;

pub use comparison::energy_match::{EnergyMatchInput, EnergyMatchReport, energy_match_report};
pub use comparison::screening::{ScreeningReport, ScreeningSelection, screening_report};
pub use comparison::selection::{
    ManualDecision, ManualSelectionInput, list_manual_selections, record_manual_selection,
};
pub use comparison::{ComparisonQuery, ComparisonReport, MatchRule, compare_runs};
pub use errors::AdmissionError;
pub use goodput::{GoodputReport, pretrain_goodput};
pub use jobs::admit_job;
pub use records::evaluation_plan::{
    EvaluationPlan, EvaluationPlanInput, evaluation_plan, load_evaluation_plan,
};
pub use records::planning::{FixedTppReport, fixed_tpp_report, verify_experiment_candidate};
pub use records::{ExperimentInput, PlanCheck, preview_experiment, register_experiment};

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::get;
use lillm_registry::Db;
use lillm_telemetry::ledger::{Ledger, Owner};
use tokio::sync::Semaphore;
use utoipa_axum::{router::OpenApiRouter, routes};

/// Controls the local listener, canonical runtime directory and optional Studio.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Loopback listener address. Use an authenticated proxy or SSH for private access.
    pub bind: SocketAddr,
    /// Directory containing `registry.sqlite3` and published LiLLM resources.
    pub data_root: PathBuf,
    /// Optional directory containing the prebuilt Studio, not its source tree.
    pub studio_dir: Option<PathBuf>,
    /// Additional exact authorities accepted in Host, including an explicit port where used.
    pub allowed_hosts: Vec<String>,
    /// Additional exact HTTPS origins for an owner-authenticated reverse proxy.
    pub allowed_origins: Vec<String>,
    /// Trusted local owner identity. A request cannot supply this identity.
    pub owner: Option<String>,
}

impl ServerConfig {
    /// Start with only loopback hosts accepted and no HTTP owner writes.
    pub fn local(bind: SocketAddr, data_root: PathBuf) -> Self {
        Self {
            bind,
            data_root,
            studio_dir: None,
            allowed_hosts: Vec::new(),
            allowed_origins: Vec::new(),
            owner: None,
        }
    }
}

/// Failure to configure or run the listener.
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// Non-loopback listeners or invalid authority configuration.
    #[error("invalid HTTP configuration: {0}")]
    Config(&'static str),
    /// Registry start-up failure.
    #[error(transparent)]
    Registry(#[from] lillm_registry::RegistryError),
    /// Ledger start-up failure.
    #[error(transparent)]
    Ledger(#[from] lillm_telemetry::ledger::LedgerError),
    /// Directory or listener failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

type State = Arc<App>;

struct App {
    db: Db,
    ledger: Ledger,
    root: files::Root,
    studio: Option<files::Root>,
    guard: guard::Guard,
    owner: Option<Owner>,
    streams: Arc<Semaphore>,
    io: Arc<Semaphore>,
    readers: events::Readers,
}

/// Load durable storage and construct the HTTP router without starting a worker or listener.
pub async fn router(config: ServerConfig) -> Result<Router, ServerError> {
    let guard = guard::Guard::new(&config)?;
    let owner = config.owner.map(Owner::new).transpose()?;
    let root = files::Root::open(&config.data_root)?;
    let studio = config
        .studio_dir
        .as_deref()
        .map(files::open_studio)
        .transpose()?;
    let db_path = config.data_root.join("registry.sqlite3");
    let db = Db::open(&db_path).await?;
    let ledger = Ledger::open(&db_path).await?;
    let state = Arc::new(App {
        db,
        ledger,
        root,
        studio,
        guard,
        owner,
        streams: Arc::new(Semaphore::new(16)),
        io: Arc::new(Semaphore::new(8)),
        readers: events::Readers::default(),
    });
    let (api, _) = api_routes().split_for_parts();
    let api = api
        .route("/openapi.json", get(openapi_json))
        .fallback(errors::not_found)
        .method_not_allowed_fallback(errors::method_not_allowed)
        .layer(DefaultBodyLimit::max(guard::MAX_BODY));
    Ok(Router::new()
        .nest("/api/v1", api)
        .route("/api", get(errors::not_found))
        .nest("/api", Router::new().fallback(errors::not_found))
        .fallback(files::studio)
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            guard::validate,
        ))
        .with_state(state))
}

/// Listen on the configured loopback address, stopping gracefully on `shutdown`.
pub async fn serve(
    mut config: ServerConfig,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), ServerError> {
    if !config.bind.ip().is_loopback() {
        return Err(ServerError::Config("bind address must be loopback"));
    }
    let listener = tokio::net::TcpListener::bind(config.bind).await?;
    config.bind = listener.local_addr()?;
    let app = router(config).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

fn api_routes() -> OpenApiRouter<State> {
    OpenApiRouter::new()
        .routes(routes!(jobs::health))
        .routes(routes!(jobs::capabilities))
        .routes(routes!(jobs::list_jobs, jobs::submit_job))
        .routes(routes!(jobs::get_job))
        .routes(routes!(jobs::cancel_job))
        .routes(routes!(jobs::cancel_run))
        .routes(routes!(jobs::submit_generate))
        .routes(routes!(jobs::cancel_generate))
        .routes(routes!(jobs::submit_inspect))
        .routes(routes!(records::list_runs))
        .routes(routes!(records::get_run))
        .routes(routes!(goodput::run_goodput))
        .routes(routes!(records::list_datasets))
        .routes(routes!(records::get_dataset))
        .routes(routes!(records::list_tokenizers))
        .routes(routes!(records::get_tokenizer))
        .routes(routes!(records::list_configs))
        .routes(routes!(records::get_config))
        .routes(routes!(statistical::list_models))
        .routes(routes!(statistical::get_model))
        .routes(routes!(
            records::list_experiments,
            records::create_experiment
        ))
        .routes(routes!(records::dry_run_experiment))
        .routes(routes!(records::get_experiment))
        .routes(routes!(records::evaluation_plan::create))
        .routes(routes!(records::evaluation_plan::preview))
        .routes(routes!(records::evaluation_plan::get))
        .routes(routes!(comparison::matched_quality))
        .routes(routes!(comparison::energy_match::energy_match))
        .routes(routes!(records::planning::get_fixed_tpp))
        .routes(routes!(comparison::screening::screen))
        .routes(routes!(
            comparison::selection::select,
            comparison::selection::selections
        ))
        .routes(routes!(records::list_checkpoints))
        .routes(routes!(records::get_checkpoint))
        .routes(routes!(records::list_exports))
        .routes(routes!(records::get_export))
        .routes(routes!(files::download))
        .routes(routes!(resources::inspect_model))
        .routes(routes!(resources::inspect_profile))
        .routes(routes!(resources::tokenize))
        .routes(routes!(resources::detokenize))
        .routes(routes!(resources::vocabulary))
        .routes(routes!(resources::merges))
        .routes(routes!(resources::dataset_samples))
        .routes(routes!(resources::dataset_difficulty))
        .routes(routes!(resources::export_preflight))
        .routes(routes!(energy::status))
        .routes(routes!(energy::history))
        .routes(routes!(energy::csv))
        .routes(routes!(energy::approval))
        .routes(routes!(energy::approve))
        .routes(routes!(energy::external))
        .routes(routes!(energy::release))
        .routes(routes!(events::subscribe))
        .routes(routes!(events::snapshot))
}

/// Generate the Studio client contract with `openapi-typescript` from this document.
pub fn openapi() -> utoipa::openapi::OpenApi {
    let (_, mut api) = api_routes().split_for_parts();
    use utoipa::PartialSchema as _;

    // Override types on IntoParams reference components without collecting them.
    api.components
        .get_or_insert_with(Default::default)
        .schemas
        .extend([
            ("Kind".into(), events::Kind::schema()),
            ("Stream".into(), events::Stream::schema()),
        ]);
    api.info.title = "LiLLM local control plane".into();
    api.info.version = "1.0.0".into();
    api.servers = Some(vec![utoipa::openapi::Server::new("/api/v1")]);
    api
}

async fn openapi_json() -> axum::Json<utoipa::openapi::OpenApi> {
    axum::Json(openapi())
}

#[cfg(test)]
#[test]
fn openapi_has_no_dangling_local_references() {
    fn check(value: &serde_json::Value, document: &serde_json::Value) {
        match value {
            serde_json::Value::Object(fields) => {
                if let Some(pointer) = fields
                    .get("$ref")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|reference| reference.strip_prefix('#'))
                {
                    assert!(
                        document.pointer(pointer).is_some(),
                        "unresolved OpenAPI reference: #{pointer}"
                    );
                }
                for child in fields.values() {
                    check(child, document);
                }
            }
            serde_json::Value::Array(items) => {
                for child in items {
                    check(child, document);
                }
            }
            _ => {}
        }
    }

    let document = serde_json::json!(openapi());
    check(&document, &document);
}
