/**
 * Runtime decoders for every control-plane response the Studio consumes.
 *
 * Static types are generated from `contract/openapi.json` (`openapi.d.ts`); these
 * Effect Schemas validate the untrusted wire data. The assertions at the end of the
 * file fail `bun run check` when a decoder drifts from the generated contract:
 * enums must match exactly, and decoders must cover every required field.
 */
import { Schema } from 'effect';
import type { components } from './openapi';

type Wire = components['schemas'];

// ---- Scalars ----------------------------------------------------------------

/** Registry identifiers are UUIDs (v7 in practice). */
export const Uuid = Schema.String.check(Schema.isUUID());
/** Exact integers on the wire: counts, steps, bytes, joules. Rejects unsafe integers. */
export const Int = Schema.Int;
export const Count = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0));
/** Floating point readings; NaN and infinities are rejected. */
export const Real = Schema.Finite;
/** RFC 3339 UTC timestamp as serialised by `jiff`. */
export const Timestamp = Schema.String.check(
	Schema.isPattern(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})$/)
);
export const Sha256 = Schema.String.check(Schema.isPattern(/^[0-9a-f]{64}$/));
/** Field that the server may omit or send as `null`; both mean "not available". */
const maybe = <S extends Schema.Top>(schema: S) => Schema.optional(Schema.NullOr(schema));

// ---- Enumerations -----------------------------------------------------------

export const Operation = Schema.Literals([
	'download_dataset',
	'prepare_dataset',
	'train_tokenizer',
	'pretrain',
	'sft',
	'lora',
	'dpo',
	'grpo',
	'distill',
	'evaluate',
	'benchmark',
	'qualify',
	'generate',
	'export_model',
	'export_metrics',
	'quantise',
	'inspect',
	'statistical_fit',
	'statistical_evaluate',
	'statistical_generate'
]);
export type Operation = typeof Operation.Type;

export const JobState = Schema.Literals([
	'queued',
	'validating',
	'reserved',
	'running',
	'cancel_requested',
	'stopping',
	'completed',
	'failed',
	'cancelled',
	'budget_stopped',
	'interrupted',
	'reconciling'
]);
export type JobState = typeof JobState.Type;

export const Availability = Schema.Literals(['queued', 'running', 'ready', 'failed']);
export const ExportState = Schema.Literals(['queued', 'running', 'validated', 'failed', 'unsupported']);
export const ExportCategory = Schema.Literals(['model', 'metrics']);
export const ExperimentState = Schema.Literals([
	'draft',
	'queued',
	'running',
	'completed',
	'failed',
	'cancelled',
	'budget_stopped'
]);
export const SourceKind = Schema.Literals([
	'wall_meter_feed',
	'conservative_bound',
	'fixture_fake',
	'unavailable'
]);
export const Format = Schema.Literals(['safe_tensors', 'onnx', 'gguf']);
export type Format = typeof Format.Type;
export const Dtype = Schema.Literals(['f32', 'bf16']);
export const Quantisation = Schema.Literals(['none', 'q8_0', 'q4_k_m']);
export type Quantisation = typeof Quantisation.Type;
export const DatasetSource = Schema.Literals(['fixture', 'tiny_stories']);
export const TokenizerProfile = Schema.Literals(['lillm_default', 'qwen2']);
export const SplitName = Schema.Literals(['train', 'validation', 'test']);
export const SelectionRule = Schema.Literals([
	'lowest_validation_cross_entropy',
	'lowest_validation_bits_per_byte'
]);
export const LedgerReason = Schema.Literals([
	'reservation',
	'charge',
	'release',
	'correction',
	'owner_external',
	'reconcile',
	'reserve_release',
	'migration'
]);
export const Reconciliation = Schema.Literals(['ok', 'pending', 'reconciled']);
export const StreamName = Schema.Literals(['metrics', 'hardware', 'samples']);
export type StreamName = typeof StreamName.Type;

// ---- Envelopes --------------------------------------------------------------

export const ErrorBody = Schema.Struct({
	code: Schema.String,
	message: Schema.String,
	details: Schema.optional(Schema.Unknown),
	request_id: Uuid
});
export type ErrorBody = typeof ErrorBody.Type;

/** Paged list `{items, limit, offset}` used by every registry collection. */
export const Listing = <S extends Schema.Top>(item: S) =>
	Schema.Struct({ items: Schema.Array(item), limit: Count, offset: Count });

export const Accepted = Schema.Struct({ id: Uuid, status: JobState, status_url: Schema.String });
export type Accepted = typeof Accepted.Type;

export const Created = Schema.Struct({ id: Uuid });

// ---- Health -----------------------------------------------------------------

export const Health = Schema.Struct({
	schema_version: Count,
	server_ready: Schema.Boolean,
	worker_ready: Schema.Boolean,
	cpu_available: Schema.Boolean,
	cuda_available: Schema.Boolean,
	measurement_approved: Schema.Boolean,
	measurement_healthy: maybe(Schema.Boolean),
	latest_heartbeat_at: maybe(Timestamp)
});
export type Health = typeof Health.Type;

export const Capabilities = Schema.Struct({
	schema_version: Count,
	health: Health,
	cpu_backend: maybe(Schema.String),
	cuda_backend: maybe(Schema.String),
	cpu_job_kinds: Schema.Array(Operation),
	cuda_job_kinds: Schema.Array(Operation),
	electricity_source: maybe(Schema.String),
	owner_controls_enabled: Schema.Boolean,
	max_body_bytes: Count,
	max_generation_prompt_bytes: Count,
	max_generation_tokens: Count,
	max_list_items: Count
});
export type Capabilities = typeof Capabilities.Type;

// ---- Jobs -------------------------------------------------------------------

export const JobView = Schema.Struct({
	id: Uuid,
	kind: Operation,
	status: JobState,
	run_id: maybe(Uuid),
	priority: Int,
	max_cost_micro_eur: maybe(Int),
	created_at: maybe(Timestamp),
	started_at: maybe(Timestamp),
	finished_at: maybe(Timestamp),
	heartbeat_at: maybe(Timestamp),
	cancel_requested: Schema.Boolean,
	attempt: Count,
	progress_json: Schema.Unknown,
	result_json: Schema.optional(Schema.Unknown),
	error_json: Schema.optional(Schema.Unknown)
});
export type JobView = typeof JobView.Type;
export const JobListing = Listing(JobView);

// ---- Registry resources -----------------------------------------------------

export const DatasetView = Schema.Struct({
	id: Uuid,
	name: Schema.String,
	status: Availability,
	manifest_json: Schema.Unknown,
	created_at: Timestamp
});
export type DatasetView = typeof DatasetView.Type;
export const DatasetListing = Listing(DatasetView);

export const TokenizerView = Schema.Struct({
	id: Uuid,
	name: Schema.String,
	dataset_id: maybe(Uuid),
	status: Availability,
	manifest_json: Schema.Unknown,
	created_at: Timestamp
});
export type TokenizerView = typeof TokenizerView.Type;
export const TokenizerListing = Listing(TokenizerView);

export const RunView = Schema.Struct({
	id: Uuid,
	kind: Operation,
	stage: Schema.String,
	experiment_id: maybe(Uuid),
	parent_run_id: maybe(Uuid),
	config_digest: Schema.String,
	dataset_id: Uuid,
	tokenizer_id: Uuid,
	base_checkpoint_id: maybe(Uuid),
	/** Decimal string: a u64 seed does not fit a JavaScript number. */
	seed: Schema.String.check(Schema.isPattern(/^\d{1,20}$/)),
	status: JobState,
	created_at: Timestamp,
	started_at: maybe(Timestamp),
	finished_at: maybe(Timestamp),
	attempt_count: Count,
	last_checkpoint_id: maybe(Uuid),
	summary_json: Schema.optional(Schema.Unknown),
	failure_json: Schema.optional(Schema.Unknown),
	lineage_json: Schema.Unknown
});
export type RunView = typeof RunView.Type;
export const RunListing = Listing(RunView);

export const CheckpointView = Schema.Struct({
	id: Uuid,
	run_id: Uuid,
	attempt_id: Uuid,
	job_id: Uuid,
	optimizer_step: Count,
	kind: Schema.String,
	bytes: Count,
	metrics_json: Schema.Unknown,
	parent_checkpoint_id: maybe(Uuid),
	created_at: Timestamp,
	verified: Schema.Boolean
});
export type CheckpointView = typeof CheckpointView.Type;
export const CheckpointListing = Listing(CheckpointView);

export const ExportView = Schema.Struct({
	id: Uuid,
	kind: ExportCategory,
	format: Schema.String,
	source_checkpoint_id: maybe(Uuid),
	source_run_ids: Schema.Array(Uuid),
	request_json: Schema.Unknown,
	status: ExportState,
	validation_json: Schema.optional(Schema.Unknown),
	file_bytes: maybe(Count),
	runtime_versions_json: Schema.Unknown,
	created_at: Timestamp,
	finished_at: maybe(Timestamp),
	reason: maybe(Schema.String)
});
export type ExportView = typeof ExportView.Type;
export const ExportListing = Listing(ExportView);

export const ConfigView = Schema.Struct({
	digest: Schema.String,
	config_json: Schema.Unknown,
	parameter_count: Count,
	family: Schema.String,
	profile: Schema.String
});
export type ConfigView = typeof ConfigView.Type;
export const ConfigListing = Listing(ConfigView);

export const ExperimentView = Schema.Struct({
	id: Uuid,
	version: Count,
	parent_id: maybe(Uuid),
	status: ExperimentState,
	allocated_cost_micro_eur: Int,
	config_json: Schema.Unknown,
	selection_rule: Schema.Unknown,
	created_at: Timestamp
});
export type ExperimentView = typeof ExperimentView.Type;
export const ExperimentListing = Listing(ExperimentView);

export const PlanCheck = Schema.Struct({
	version: Count,
	candidates: Count,
	allocated_cost_micro_eur: Int,
	protocol: Schema.optional(Schema.Unknown),
	fixed_tpp_targets: Schema.Array(Schema.Unknown)
});
export type PlanCheck = typeof PlanCheck.Type;

export const StatisticalModelView = Schema.Struct({
	id: Uuid,
	format_version: Count,
	artifact_digest: Sha256,
	bytes: Count,
	dataset_id: Uuid,
	tokenizer_id: Uuid,
	source: Schema.Unknown,
	fit_job_id: Uuid,
	facts: Schema.Unknown,
	created_at: Timestamp
});
export type StatisticalModelView = typeof StatisticalModelView.Type;
export const StatisticalModelListing = Listing(StatisticalModelView);

export const GoodputReport = Schema.Struct({
	run_id: Uuid,
	checkpoint_id: maybe(Uuid),
	optimizer_step: Count,
	valid_tokens: maybe(Count),
	estimated_model_flops: maybe(Real),
	reservations: Count,
	timed_reservations: Count,
	known_active_ns: Count,
	active_ns: maybe(Count),
	classified_ns: Schema.Unknown,
	mfu: Schema.Unknown
});
export type GoodputReport = typeof GoodputReport.Type;

// ---- Data and tokenizer resources -------------------------------------------

export const Sample = Schema.Struct({
	id: Schema.String,
	text: Schema.String,
	text_bytes: Count,
	truncated: Schema.Boolean,
	sha256: Sha256
});
export type Sample = typeof Sample.Type;
export const Samples = Schema.Array(Sample);

export const DifficultyInspection = Schema.Struct({
	dataset_id: Uuid,
	tokenizer_id: Uuid,
	buckets: Count,
	sha256: Sha256,
	split: SplitName,
	corpus_id: Schema.String,
	source_documents_sha256: Schema.String,
	documents: Count,
	algorithm_sha256: Schema.String,
	definition: Schema.String,
	unicode_version: Schema.Array(Count),
	/** Feature minima in millionths, in definition order. */
	minimum: Schema.Array(Count),
	/** Feature maxima in millionths, in definition order. */
	maximum: Schema.Array(Count),
	upper_bounds: Schema.Array(Count),
	bucket_counts: Schema.Array(Count),
	shards_sha256: Schema.String,
	eligible_documents: Count,
	eligible_raw_targets: Count,
	eligible_raw_bytes: Count
});
export type DifficultyInspection = typeof DifficultyInspection.Type;

const TokenId = Count.check(Schema.isLessThanOrEqualTo(65535));
const Byte = Count.check(Schema.isLessThanOrEqualTo(255));

export const Token = Schema.Struct({
	id: TokenId,
	bytes: Schema.Array(Byte),
	truncated: Schema.Boolean,
	is_special: Schema.Boolean
});
export type Token = typeof Token.Type;
export const TokenListing = Listing(Token);

export const Merge = Schema.Struct({
	rank: Count,
	left: TokenId,
	right: TokenId,
	new_id: TokenId,
	count_at_merge: Count
});
export type Merge = typeof Merge.Type;
export const MergeListing = Listing(Merge);

export const Encoded = Schema.Struct({
	token_ids: Schema.Array(TokenId),
	text_bytes: Count,
	token_count: Count
});
export type Encoded = typeof Encoded.Type;
export const Decoded = Schema.Struct({ text: Schema.String });

// ---- Model inspection -------------------------------------------------------

export const TensorShape = Schema.Struct({
	name: Schema.String,
	shape: Schema.Array(Count),
	parameter_count: Count,
	aliases: Schema.Array(Schema.String)
});
export type TensorShape = typeof TensorShape.Type;

export const ModelInspection = Schema.Struct({
	schema_version: Count,
	digest: Schema.String,
	family: Schema.String,
	parameter_count: Count,
	trainable_parameter_count: Count,
	ngram_cost: Schema.optional(Schema.Unknown),
	context_tokens: Count,
	physical_layers: Count,
	max_inference_loops: maybe(Count),
	tensors: Schema.Array(TensorShape),
	config_json: Schema.Unknown
});
export type ModelInspection = typeof ModelInspection.Type;

// ---- Exports ----------------------------------------------------------------

export const ExportCheck = Schema.Struct({
	configuration_eligible: Schema.Boolean,
	reason: maybe(Schema.String),
	runtime_available: maybe(Schema.Boolean)
});
export type ExportCheck = typeof ExportCheck.Type;

// ---- Energy -----------------------------------------------------------------

export const ApprovalView = Schema.Struct({
	id: Uuid,
	source_kind: SourceKind,
	tariff_micro_eur_per_kwh: Int,
	bound_watts_milli: maybe(Count),
	valid_from: Timestamp,
	valid_until: Timestamp,
	allow_reserve: Schema.Boolean,
	is_fixture: Schema.Boolean
});
export type ApprovalView = typeof ApprovalView.Type;
export const MaybeApproval = Schema.NullOr(ApprovalView);

export const EnergyStatus = Schema.Struct({
	schema_version: Count,
	cap_micro_eur: Int,
	planned_micro_eur: Int,
	charged_micro_eur: Int,
	held_micro_eur: Int,
	locked_reserve_micro_eur: Int,
	budget_remaining_micro_eur: Int,
	pending_unreconciled: Count,
	revision: Count,
	migration_blocked: Schema.Boolean,
	is_fixture: Schema.Boolean,
	approval: maybe(ApprovalView),
	source_healthy: maybe(Schema.Boolean),
	owner_controls_enabled: Schema.Boolean
});
export type EnergyStatus = typeof EnergyStatus.Type;

export const LedgerItem = Schema.Struct({
	sequence: Int,
	id: Uuid,
	job_id: maybe(Uuid),
	run_id: maybe(Uuid),
	reservation_id: maybe(Uuid),
	source_kind: maybe(Schema.String),
	start_utc: Timestamp,
	end_utc: Timestamp,
	elapsed_ms: Count,
	energy_joules: maybe(Count),
	cost_micro_eur: Int,
	tariff_micro_eur_per_kwh: maybe(Int),
	is_estimate: Schema.Boolean,
	is_bound: Schema.Boolean,
	reason: LedgerReason,
	provenance: Schema.Unknown,
	reconciliation_status: Reconciliation,
	fixture: Schema.Boolean
});
export type LedgerItem = typeof LedgerItem.Type;

export const LedgerPage = Schema.Struct({
	items: Schema.Array(LedgerItem),
	next_after: maybe(Int),
	limit: Count
});
export type LedgerPage = typeof LedgerPage.Type;

export const Released = Schema.Struct({
	id: Uuid,
	entry_id: Uuid,
	amount_micro_eur: Int,
	released_at: Timestamp
});

// ---- Events -----------------------------------------------------------------

/**
 * Canonical telemetry envelope. `payload` stays `unknown` here and is decoded per
 * `kind` in `telemetry.ts`, so an unrecognised payload is reported, not dropped.
 */
export const TelemetryEnvelope = Schema.Struct({
	schema_version: Count,
	run_id: Uuid,
	attempt_id: Uuid,
	sequence: Count,
	timestamp: Timestamp,
	elapsed_ms: Count,
	kind: Schema.String,
	payload: Schema.Unknown
});
export type TelemetryEnvelope = typeof TelemetryEnvelope.Type;

export const Snapshot = Schema.Struct({
	schema_version: Count,
	stream_watermark: Count,
	next_after: Count,
	items: Schema.Array(TelemetryEnvelope)
});
export type Snapshot = typeof Snapshot.Type;

export const Resync = Schema.Struct({
	reason: Schema.String,
	snapshot_url: Schema.String,
	stream_watermark: Count
});
export type Resync = typeof Resync.Type;

/** `details` of a 409 `event_gap` response. */
export const GapDetails = Schema.Struct({ snapshot_url: Schema.String, stream_watermark: Count });

// ---- Static compatibility with the generated OpenAPI types ------------------

type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;
type Expect<T extends true> = T;
type RequiredKeys<T> = { [K in keyof T]-?: object extends Pick<T, K> ? never : K }[keyof T];
/** A decoder must at least read every field the contract marks as required. */
type Covers<Decoder, Contract> = Exclude<RequiredKeys<Contract>, keyof Decoder> extends never ? true : false;

export type ContractAssertions = [
	Expect<Equal<Operation, Wire['Operation']>>,
	Expect<Equal<JobState, Wire['JobState']>>,
	Expect<Equal<typeof Availability.Type, Wire['Availability']>>,
	Expect<Equal<typeof ExportState.Type, Wire['ExportState']>>,
	Expect<Equal<typeof ExportCategory.Type, Wire['ExportCategory']>>,
	Expect<Equal<typeof ExperimentState.Type, Wire['ExperimentState']>>,
	Expect<Equal<typeof SourceKind.Type, Wire['SourceKind']>>,
	Expect<Equal<Format, Wire['Format']>>,
	Expect<Equal<typeof Dtype.Type, Wire['Dtype']>>,
	Expect<Equal<Quantisation, Wire['Quantisation']>>,
	Expect<Equal<typeof DatasetSource.Type, Wire['Source']>>,
	Expect<Equal<typeof TokenizerProfile.Type, Wire['Profile']>>,
	Expect<Equal<typeof SplitName.Type, Wire['SplitName']>>,
	Expect<Equal<typeof SelectionRule.Type, Wire['SelectionRule']>>,
	Expect<Equal<typeof LedgerReason.Type, Wire['LedgerReason']>>,
	Expect<Equal<typeof Reconciliation.Type, Wire['Reconciliation']>>,
	Expect<Covers<ErrorBody, Wire['ErrorBody']>>,
	Expect<Covers<Accepted, Wire['Accepted']>>,
	Expect<Covers<Health, Wire['Health']>>,
	Expect<Covers<Capabilities, Wire['Capabilities']>>,
	Expect<Covers<JobView, Wire['JobView']>>,
	Expect<Covers<DatasetView, Wire['DatasetView']>>,
	Expect<Covers<TokenizerView, Wire['TokenizerView']>>,
	Expect<Covers<RunView, Wire['RunView']>>,
	Expect<Covers<CheckpointView, Wire['CheckpointView']>>,
	Expect<Covers<ExportView, Wire['ExportView']>>,
	Expect<Covers<ConfigView, Wire['ConfigView']>>,
	Expect<Covers<ExperimentView, Wire['ExperimentView']>>,
	Expect<Covers<PlanCheck, Wire['PlanCheck']>>,
	Expect<Covers<StatisticalModelView, Wire['StatisticalModelView']>>,
	Expect<Covers<GoodputReport, Wire['GoodputReport']>>,
	Expect<Covers<Sample, Wire['Sample']>>,
	Expect<Covers<DifficultyInspection, Wire['DifficultyInspection']>>,
	Expect<Covers<Token, Wire['Token']>>,
	Expect<Covers<Merge, Wire['Merge']>>,
	Expect<Covers<Encoded, Wire['Encoded']>>,
	Expect<Covers<TensorShape, Wire['TensorShape']>>,
	Expect<Covers<ModelInspection, Wire['ModelInspection']>>,
	Expect<Covers<ExportCheck, Wire['ExportCheck']>>,
	Expect<Covers<ApprovalView, Wire['ApprovalView']>>,
	Expect<Covers<EnergyStatus, Wire['EnergyStatus']>>,
	Expect<Covers<LedgerItem, Wire['LedgerItem']>>,
	Expect<Covers<LedgerPage, Wire['LedgerPage']>>,
	Expect<Covers<typeof Released.Type, Wire['Released']>>,
	Expect<Covers<TelemetryEnvelope, Wire['EventHeaders'] & { kind: string; payload: unknown }>>,
	Expect<Covers<Snapshot, Wire['Snapshot']>>,
	Expect<Covers<Resync, Wire['Resync']>>
];
