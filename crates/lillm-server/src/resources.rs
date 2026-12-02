use std::io::Read;
use std::num::NonZeroU8;
use std::path::Path;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use lillm_core::config::{Family, ModelConfig};
use lillm_core::registry::{
    NgramCost, count_trainable_parameters, count_unique_parameters, ngram_cost, parameter_layout,
};
use lillm_data::dataset::{CorpusManifest, Split, sample_split};
use lillm_data::prepared::{PreparedManifest, verify_source};
use lillm_data::shards::validate_manifest;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_inference::capability::{ExportTarget, GgufPrecision, preflight};
use lillm_registry::{DatasetRecord, ResourceStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Input, Params};
use crate::files::{Root, blocking, missing_file};
use crate::wire::{Dtype, Format, Listing, Pagination, Quantisation, listing, redact};

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelInput {
    config_toml: String,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct ModelInspection {
    schema_version: u32,
    digest: String,
    family: String,
    parameter_count: u64,
    trainable_parameter_count: u64,
    ngram_cost: Option<NgramCostView>,
    context_tokens: usize,
    physical_layers: u32,
    max_inference_loops: Option<u32>,
    tensors: Vec<TensorShape>,
    config_json: Value,
}

#[derive(Serialize, ToSchema)]
struct TensorShape {
    name: String,
    shape: Vec<usize>,
    parameter_count: u64,
    aliases: Vec<String>,
}

#[derive(Serialize, ToSchema)]
struct NgramCostView {
    table_parameters: u64,
    reserved_parameters: u64,
    projection_parameters: u64,
    weight_bytes_fp32: u64,
    adamw_table_state_bytes_fp32: u64,
    adamw_state_bytes_fp32: u64,
    hybrid_state_bytes_fp32: u64,
    embedding_read_bytes_fp32_per_token: u64,
}

impl From<NgramCost> for NgramCostView {
    fn from(cost: NgramCost) -> Self {
        Self {
            table_parameters: cost.table_parameters.get(),
            reserved_parameters: cost.reserved_parameters.get(),
            projection_parameters: cost.projection_parameters.get(),
            weight_bytes_fp32: cost.weight_bytes_fp32,
            adamw_table_state_bytes_fp32: cost.adamw_table_state_bytes_fp32,
            adamw_state_bytes_fp32: cost.adamw_state_bytes_fp32,
            hybrid_state_bytes_fp32: cost.hybrid_state_bytes_fp32,
            embedding_read_bytes_fp32_per_token: cost.embedding_read_bytes_fp32_per_token,
        }
    }
}

fn inspect(config: ModelConfig) -> ApiResult<Json<ModelInspection>> {
    let shape = config.shape();
    if shape.n_layers > 128 || shape.context_length > 32_768 || shape.vocab_size > u16::MAX as usize
    {
        return Err(ApiError::invalid(
            "Model exceeds inspection bounds for layers, context or vocabulary",
        ));
    }
    let tensors = parameter_layout(&config)
        .map_err(|error| {
            tracing::debug!(%error, "model layout rejected");
            ApiError::invalid("Tensor layout is not representable")
        })?
        .into_iter()
        .map(|tensor| TensorShape {
            name: tensor.name,
            shape: tensor.shape,
            parameter_count: tensor.count.get(),
            aliases: tensor.aliases,
        })
        .collect();
    let family = match config.family() {
        Family::Dense => "dense",
        Family::Loop => "loop",
        Family::QwenCompatible => "qwen_compatible",
    };
    Ok(Json(ModelInspection {
        schema_version: config.schema_version(),
        digest: config.digest(),
        family: family.into(),
        parameter_count: count_unique_parameters(&config)
            .map_err(ApiError::internal)?
            .get(),
        trainable_parameter_count: count_trainable_parameters(&config)
            .map_err(ApiError::internal)?
            .get(),
        ngram_cost: ngram_cost(&config)
            .map_err(ApiError::internal)?
            .map(NgramCostView::from),
        context_tokens: shape.context_length,
        physical_layers: shape.n_layers,
        max_inference_loops: config.recurrence().map(|config| config.max_inference_loops),
        tensors,
        config_json: redact(serde_json::to_value(&config).map_err(ApiError::internal)?),
    }))
}

#[utoipa::path(post, path = "/models/configs/inspect", request_body = ModelInput,
    responses((status = 200, body = ModelInspection), (status = 422, body = ErrorBody)))]
pub(crate) async fn inspect_model(
    Input(input): Input<ModelInput>,
) -> ApiResult<Json<ModelInspection>> {
    let config = ModelConfig::from_toml_str(&input.config_toml)
        .map_err(|_| ApiError::invalid("Invalid model configuration TOML"))?;
    inspect(config)
}

#[utoipa::path(get, path = "/models/configs/profiles/{name}", params(("name" = String, Path)),
    responses((status = 200, body = ModelInspection), (status = 404, body = ErrorBody)))]
pub(crate) async fn inspect_profile(Id(name): Id<String>) -> ApiResult<Json<ModelInspection>> {
    inspect(
        ModelConfig::profile_preset(&name)
            .ok_or_else(|| ApiError::missing("Unknown model profile"))?,
    )
}

pub(crate) fn small_file(root: &Root, path: &Path, bound: u64) -> ApiResult<Vec<u8>> {
    let file = root.file(path).map_err(resource_file_error)?;
    if file.metadata().map_err(ApiError::internal)?.len() > bound {
        return Err(ApiError::conflict(
            "stored_size_limit",
            "Published metadata exceeds its size limit",
        ));
    }
    let mut bytes = Vec::new();
    file.take(bound + 1)
        .read_to_end(&mut bytes)
        .map_err(ApiError::internal)?;
    if bytes.len() as u64 > bound {
        return Err(ApiError::conflict(
            "stored_size_limit",
            "Published metadata exceeds its size limit",
        ));
    }
    Ok(bytes)
}

fn resource_file_error(error: std::io::Error) -> ApiError {
    if missing_file(&error) {
        ApiError::missing("Published resource file not found")
    } else {
        ApiError::internal(error)
    }
}

fn tokenizer_error(error: lillm_data::tokenizer::TokenizerError) -> ApiError {
    tracing::error!(%error, "stored tokenizer failed verification");
    ApiError::conflict(
        "tokenizer_integrity",
        "Published tokenizer did not pass verification",
    )
}

async fn tokenizer(state: &crate::State, id: Uuid) -> ApiResult<BpeTokenizer> {
    let record = state
        .db
        .registry()
        .get_tokenizer(id)
        .await?
        .ok_or_else(|| ApiError::missing("Tokenizer not found"))?;
    if record.status != ResourceStatus::Ready {
        return Err(ApiError::conflict(
            "tokenizer_unavailable",
            "Tokenizer is not ready",
        ));
    }
    let root = state.root.clone();
    blocking(state, move || {
        let parent = Path::new("tokenizers").join(id.to_string());
        let manifest = small_file(&root, &parent.join("manifest.json"), 16 * 1024 * 1024)?;
        let tokenizer = small_file(&root, &parent.join("tokenizer.json"), 16 * 1024 * 1024)?;
        let model =
            BpeTokenizer::from_saved_bytes(&tokenizer, &manifest).map_err(tokenizer_error)?;
        if let Some(expected) = record
            .manifest_json
            .get("tokenizer_json_sha256")
            .and_then(Value::as_str)
        {
            let persisted: Value = serde_json::from_slice(&manifest).map_err(ApiError::internal)?;
            if persisted
                .get("tokenizer_json_sha256")
                .and_then(Value::as_str)
                != Some(expected)
            {
                return Err(ApiError::conflict(
                    "tokenizer_integrity",
                    "Published tokenizer did not match the registry digest",
                ));
            }
        }
        Ok(model)
    })
    .await
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Encode {
    text: String,
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Decode {
    token_ids: Vec<u16>,
    allow_special: Option<bool>,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Encoded {
    token_ids: Vec<u16>,
    text_bytes: usize,
    token_count: usize,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Decoded {
    text: String,
}

#[utoipa::path(post, path = "/tokenizers/{id}/encode", params(("id" = Uuid, Path)), request_body = Encode,
    responses((status = 200, body = Encoded), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn tokenize(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(input): Input<Encode>,
) -> ApiResult<Json<Encoded>> {
    let text_bytes = input.text.len();
    if text_bytes > 16 * 1024 {
        return Err(ApiError::invalid(
            "Text exceeds the 16384 byte encode limit",
        ));
    }
    let tokenizer = tokenizer(&state, id).await?;
    blocking(&state, move || {
        let token_ids = tokenizer
            .try_encode(&input.text)
            .map_err(|_| ApiError::invalid("Tokenizer could not encode text"))?;
        Ok(Json(Encoded {
            token_count: token_ids.len(),
            token_ids,
            text_bytes,
        }))
    })
    .await
}

#[utoipa::path(post, path = "/tokenizers/{id}/decode", params(("id" = Uuid, Path)), request_body = Decode,
    responses((status = 200, body = Decoded), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn detokenize(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(input): Input<Decode>,
) -> ApiResult<Json<Decoded>> {
    if input.token_ids.len() > 4096 {
        return Err(ApiError::invalid("Decode limit is 4096 IDs"));
    }
    let tokenizer = tokenizer(&state, id).await?;
    blocking(&state, move || {
        let bytes = input.token_ids.iter().try_fold(0usize, |total, id| {
            let bytes = tokenizer
                .token_bytes(*id)
                .ok_or_else(|| ApiError::invalid("Token ID is outside the vocabulary"))?;
            total
                .checked_add(bytes.len())
                .filter(|total| *total <= 64 * 1024)
                .ok_or_else(|| ApiError::invalid("Decoded text exceeds 65536 bytes"))
        })?;
        let text = tokenizer
            .decode(&input.token_ids, input.allow_special.unwrap_or(false))
            .map_err(|_| ApiError::invalid("Invalid UTF-8 or disallowed token ID"))?;
        debug_assert!(text.len() <= bytes);
        Ok(Json(Decoded { text }))
    })
    .await
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Token {
    id: u16,
    bytes: Vec<u8>,
    truncated: bool,
    is_special: bool,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Merge {
    rank: usize,
    left: u16,
    right: u16,
    new_id: u16,
    count_at_merge: u32,
}

#[utoipa::path(get, path = "/tokenizers/{id}/vocabulary", params(("id" = Uuid, Path), Pagination),
    responses((status = 200, body = Listing<Token>), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn vocabulary(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Params(page): Params<Pagination>,
) -> ApiResult<Json<Listing<Token>>> {
    let page = page.page()?;
    let model = tokenizer(&state, id).await?;
    let items = model
        .vocab()
        .skip(page.offset as usize)
        .take(page.limit as usize)
        .map(|(id, bytes)| Token {
            id,
            bytes: bytes[..bytes.len().min(256)].to_vec(),
            truncated: bytes.len() > 256,
            is_special: model.is_special_id(id),
        })
        .collect();
    Ok(listing(page, items))
}

#[utoipa::path(get, path = "/tokenizers/{id}/merges", params(("id" = Uuid, Path), Pagination),
    responses((status = 200, body = Listing<Merge>), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn merges(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Params(page): Params<Pagination>,
) -> ApiResult<Json<Listing<Merge>>> {
    let page = page.page()?;
    let model = tokenizer(&state, id).await?;
    let items = model
        .merges()
        .iter()
        .enumerate()
        .skip(page.offset as usize)
        .take(page.limit as usize)
        .map(|(rank, merge)| Merge {
            rank,
            left: merge.left,
            right: merge.right,
            new_id: merge.new_id,
            count_at_merge: merge.count_at_merge,
        })
        .collect();
    Ok(listing(page, items))
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct Samples {
    #[param(value_type = Option<SplitName>)]
    split: Option<Split>,
    limit: Option<u16>,
}

#[derive(ToSchema)]
#[allow(dead_code)]
#[serde(rename_all = "snake_case")]
enum SplitName {
    Train,
    Validation,
    Test,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Sample {
    id: String,
    text: String,
    text_bytes: usize,
    truncated: bool,
    sha256: String,
}

fn simple_file(text: &str) -> bool {
    !text.is_empty()
        && !text.starts_with('.')
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// The stored corpus manifest, checked against its immutable registry record.
fn registered_corpus(root: &Root, id: Uuid, record: &DatasetRecord) -> ApiResult<CorpusManifest> {
    let dir = Path::new("datasets").join(id.to_string());
    let bytes = small_file(root, &dir.join("manifest.json"), 128 * 1024)?;
    let invalid = || {
        ApiError::conflict(
            "dataset_integrity",
            "Dataset manifest did not match its registry record",
        )
    };
    let manifest = serde_json::from_slice::<CorpusManifest>(&bytes).map_err(|error| {
        tracing::error!(%error, "stored dataset manifest is not valid");
        invalid()
    })?;
    let registered = CorpusManifest::deserialize(
        record
            .manifest_json
            .get("corpus")
            .unwrap_or(&record.manifest_json),
    )
    .map_err(|error| {
        tracing::error!(%error, "registered dataset manifest is not valid");
        invalid()
    })?;
    if manifest != registered || manifest.format != lillm_data::dataset::CORPUS_FORMAT {
        return Err(invalid());
    }
    Ok(manifest)
}

#[utoipa::path(get, path = "/datasets/{id}/samples", params(("id" = Uuid, Path), Samples),
    responses((status = 200, body = [Sample]), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn dataset_samples(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Params(query): Params<Samples>,
) -> ApiResult<Json<Vec<Sample>>> {
    let limit = query.limit.unwrap_or(5);
    if !(1..=20).contains(&limit) {
        return Err(ApiError::invalid("Sample limit must be within 1 to 20"));
    }
    let record = state
        .db
        .registry()
        .get_dataset(id)
        .await?
        .ok_or_else(|| ApiError::missing("Dataset not found"))?;
    if record.status != ResourceStatus::Ready {
        return Err(ApiError::conflict(
            "dataset_unavailable",
            "Dataset is not prepared for use",
        ));
    }
    let root = state.root.clone();
    let split = query.split.unwrap_or(Split::Train);
    blocking(&state, move || {
        let dir = Path::new("datasets").join(id.to_string());
        let manifest = registered_corpus(&root, id, &record)?;
        let invalid = || {
            ApiError::conflict(
                "dataset_integrity",
                "Dataset manifest did not match its registry and split metadata",
            )
        };
        let entry = &manifest.splits[split as usize];
        if entry.split != split
            || !simple_file(&entry.raw.path)
            || entry.index.path != format!("{}.ldx", split.name())
        {
            return Err(invalid());
        }
        let raw = root
            .file(&dir.join("raw").join(&entry.raw.path))
            .map_err(resource_file_error)?;
        let index = root
            .file(&dir.join(&entry.index.path))
            .map_err(resource_file_error)?;
        let documents = sample_split(&raw, &index, entry, limit).map_err(|error| {
            tracing::error!(%error, "stored dataset sample failed verification");
            invalid()
        })?;
        Ok(Json(
            documents
                .into_iter()
                .map(|mut doc| {
                    let text_bytes = doc.text.len();
                    doc.text.truncate(doc.text.floor_char_boundary(2048));
                    Sample {
                        id: doc.id,
                        text: doc.text,
                        text_bytes,
                        truncated: text_bytes > 2048,
                        sha256: hex::encode(doc.sha256),
                    }
                })
                .collect(),
        ))
    })
    .await
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct DifficultyQuery {
    /// Tokenizer whose prepared collection holds the fit.
    tokenizer_id: Uuid,
    /// Bucket count the fit was computed for, 1 to 255.
    #[param(minimum = 1, maximum = 255)]
    buckets: u8,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct DifficultyInspection {
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    /// Bucket count the fit was computed for.
    buckets: u8,
    /// SHA-256 a curriculum recipe binds as its `scores_sha256`.
    sha256: String,
    #[schema(value_type = SplitName)]
    split: Split,
    /// Corpus identifier of the fitted training source.
    corpus_id: String,
    source_documents_sha256: String,
    /// Eligible training documents fitted and scored.
    documents: u64,
    algorithm_sha256: String,
    /// Versioned feature definitions and tie rules.
    definition: String,
    unicode_version: [u8; 3],
    /// Fitted feature minima in millionths, in definition order.
    minimum: [u64; 4],
    /// Fitted feature maxima in millionths, in definition order.
    maximum: [u64; 4],
    /// Upper-inclusive score boundaries for all but the last bucket.
    upper_bounds: Vec<u32>,
    /// Counts in ascending difficulty order, including empty buckets.
    bucket_counts: Vec<u64>,
    /// Digest of the exact training shard manifest a recipe binds as its dataset.
    shards_sha256: String,
    eligible_documents: u64,
    /// Raw next-target positions in one full pass, excluding BOS and EOS.
    eligible_raw_targets: u64,
    /// Original UTF-8 bytes of all eligible documents.
    eligible_raw_bytes: u64,
}

/// An absent optional artefact is an explicit unprepared state rather than a
/// missing route or an internal failure.
fn absent(error: ApiError, code: &'static str, message: &'static str) -> ApiError {
    if error.code() == "not_found" {
        ApiError::new(StatusCode::NOT_FOUND, code, message)
    } else {
        error
    }
}

fn prepared_integrity() -> ApiError {
    ApiError::conflict(
        "dataset_integrity",
        "Prepared dataset does not match its registered corpus and tokenizer",
    )
}

fn difficulty_error(error: lillm_data::curriculum::DifficultyError) -> ApiError {
    tracing::error!(%error, "stored difficulty scores failed verification");
    ApiError::conflict(
        "difficulty_integrity",
        "Published difficulty scores did not pass verification",
    )
}

#[utoipa::path(get, path = "/datasets/{id}/difficulty", params(("id" = Uuid, Path), DifficultyQuery),
    responses((status = 200, body = DifficultyInspection), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn dataset_difficulty(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Params(query): Params<DifficultyQuery>,
) -> ApiResult<Json<DifficultyInspection>> {
    let buckets = NonZeroU8::new(query.buckets)
        .ok_or_else(|| ApiError::invalid("Bucket count must be within 1 to 255"))?;
    let record = state
        .db
        .registry()
        .get_dataset(id)
        .await?
        .ok_or_else(|| ApiError::missing("Dataset not found"))?;
    if record.status != ResourceStatus::Ready {
        return Err(ApiError::conflict(
            "dataset_unavailable",
            "Dataset is not prepared for use",
        ));
    }
    let tokenizer = tokenizer(&state, query.tokenizer_id).await?;
    let tokenizer_id = query.tokenizer_id;
    let root = state.root.clone();
    blocking(&state, move || {
        let corpus = registered_corpus(&root, id, &record)?;
        let collection = Path::new("datasets")
            .join(id.to_string())
            .join("shards")
            .join(tokenizer_id.to_string());
        let unprepared = |error| {
            absent(
                error,
                "dataset_unprepared",
                "Dataset is not prepared for this tokenizer",
            )
        };
        let collection_manifest =
            small_file(&root, &collection.join("manifest.json"), 128 * 1024).map_err(unprepared)?;
        let prepared: PreparedManifest =
            serde_json::from_slice(&collection_manifest).map_err(|error| {
                tracing::error!(%error, "stored prepared dataset manifest is not valid");
                prepared_integrity()
            })?;
        prepared
            .validate_identity(&id.to_string(), &tokenizer_id.to_string())
            .map_err(|_| prepared_integrity())?;
        let bytes = small_file(
            &root,
            &collection.join("train").join("manifest.json"),
            4 << 20,
        )
        .map_err(unprepared)?;
        let train = validate_manifest(&bytes).map_err(|error| {
            tracing::error!(%error, "stored shard manifest failed validation");
            prepared_integrity()
        })?;
        let tokenizer_sha256 = tokenizer.digest().map_err(tokenizer_error)?;
        prepared
            .verify_shards(Split::Train, &train, Sha256::digest(&bytes).into())
            .map_err(|_| prepared_integrity())?;
        verify_source(
            Split::Train,
            &train,
            &corpus,
            tokenizer_sha256,
            tokenizer.vocab_size(),
        )
        .map_err(|_| prepared_integrity())?;
        let name = lillm_data::curriculum::difficulty_cache_name(&train, buckets)
            .map_err(difficulty_error)?;
        let path = collection
            .join("difficulty")
            .join(buckets.to_string())
            .join(name);
        let file = root.file(&path).map_err(|error| {
            absent(
                resource_file_error(error),
                "difficulty_unfitted",
                "Difficulty scores were not fitted for this bucket count",
            )
        })?;
        let scores = lillm_data::curriculum::read_difficulty(file, &train, buckets)
            .map_err(difficulty_error)?;
        let metadata = scores.metadata();
        let (major, minor, patch) = metadata.unicode_version;
        Ok(Json(DifficultyInspection {
            dataset_id: id,
            tokenizer_id,
            buckets: buckets.get(),
            sha256: hex::encode(scores.digest()),
            split: train.split,
            corpus_id: metadata.dataset_id.clone(),
            source_documents_sha256: metadata.source_documents_sha256.clone(),
            documents: metadata.documents,
            algorithm_sha256: hex::encode(metadata.algorithm_sha256),
            definition: metadata.definition.clone(),
            unicode_version: [major, minor, patch],
            minimum: metadata.minimum,
            maximum: metadata.maximum,
            upper_bounds: metadata.upper_bounds.clone(),
            bucket_counts: metadata.bucket_counts.clone(),
            shards_sha256: hex::encode(Sha256::digest(&bytes)),
            eligible_documents: train.documents,
            eligible_raw_targets: train.eligible_raw_targets().get(),
            eligible_raw_bytes: train.text_bytes,
        }))
    })
    .await
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExportOptions {
    checkpoint_id: Uuid,
    format: Format,
    dtype: Dtype,
    loops: Option<u32>,
    gguf_quantisation: Option<Quantisation>,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct ExportCheck {
    configuration_eligible: bool,
    reason: Option<String>,
    runtime_available: Option<bool>,
}

#[utoipa::path(post, path = "/exports/preflight", request_body = ExportOptions,
    responses((status = 200, body = ExportCheck), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn export_preflight(
    State(state): State<crate::State>,
    Input(options): Input<ExportOptions>,
) -> ApiResult<Json<ExportCheck>> {
    let checkpoint = crate::jobs::checkpoint(&state.db, options.checkpoint_id).await?;
    let config = crate::jobs::checkpoint_model(&state.db, &checkpoint).await?;
    let run = state
        .db
        .registry()
        .get_run(checkpoint.run_id)
        .await?
        .ok_or_else(|| ApiError::missing("Source run not found"))?;
    let target = match (
        options.format,
        options.dtype,
        options.loops,
        options.gguf_quantisation,
    ) {
        (Format::SafeTensors, Dtype::F32, None, None) => ExportTarget::SafeTensors,
        (Format::Onnx, Dtype::F32, loop_count, None) => ExportTarget::Onnx { loop_count },
        (Format::Gguf, Dtype::F32, None, precision) => ExportTarget::Gguf(match precision {
            None | Some(Quantisation::None) => GgufPrecision::F32,
            Some(Quantisation::Q8_0) => GgufPrecision::Q8_0,
            Some(Quantisation::Q4KM) => GgufPrecision::Q4KM,
        }),
        _ => {
            return Ok(Json(ExportCheck {
                configuration_eligible: false,
                reason: Some("This dtype, format and recurrence combination is unsupported".into()),
                runtime_available: None,
            }));
        }
    };
    let tokenizer = tokenizer(&state, run.tokenizer_id).await?;
    let reason = preflight(&config, &tokenizer, target)
        .err()
        .map(|error| error.to_string());
    Ok(Json(ExportCheck {
        configuration_eligible: reason.is_none(),
        reason,
        runtime_available: None,
    }))
}
