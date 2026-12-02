/**
 * Typed telemetry payloads, decoded per event `kind` (lillm-telemetry `events::payload`).
 *
 * All numeric fields carry their unit in the name. Optional readings are `null` or
 * absent when unavailable; they are never zero-filled. An event whose payload does not
 * match its declared kind becomes `{ type: 'invalid' }` with the decode message, and a
 * kind this Studio does not model becomes `{ type: 'other' }`; neither is discarded.
 */
import { Exit, Schema } from 'effect';
import { Count, Real, Uuid, type TelemetryEnvelope } from './contract';

const maybe = <S extends Schema.Top>(schema: S) => Schema.optional(Schema.NullOr(schema));

const GroupValue = Schema.Struct({ group: Schema.String, value: Real });

export const TrainStep = Schema.Struct({
	optimizer_step: Count,
	micro_step: maybe(Count),
	loop_count: maybe(Count),
	valid_tokens: Count,
	padded_tokens: Count,
	processed_tokens: Count,
	total_tokens: Count,
	train_ce_nats: Real,
	lr: Schema.Array(GroupValue),
	weight_decay: Schema.Array(GroupValue),
	grad_norm_before_clip: maybe(Real),
	grad_norm_after_clip: maybe(Real),
	update_norm: maybe(Real),
	param_norm: maybe(Real),
	tokens_per_s: maybe(Real),
	step_wall_ms: maybe(Count),
	compute_ms: maybe(Count),
	optimizer_ms: maybe(Count),
	data_ms: maybe(Count),
	wall_joules: maybe(Count),
	gpu_joules: maybe(Count),
	cost_micro_eur: maybe(Count),
	estimated_flops: maybe(Real),
	peak_vram_bytes: maybe(Count),
	elapsed_energy_source: maybe(Schema.String)
});
export type TrainStep = typeof TrainStep.Type;

export const Validation = Schema.Struct({
	optimizer_step: Count,
	split: Schema.String,
	ce_nats: Real,
	perplexity: maybe(Real),
	bpb: maybe(Real),
	n_valid_tokens: Count,
	raw_bytes: maybe(Count),
	documents: maybe(Count),
	coverage_pct: maybe(Real),
	training_progress: maybe(
		Schema.Struct({ valid_tokens: Count, estimated_model_flops: maybe(Real) })
	),
	retention: Schema.optional(Schema.Unknown),
	exposure: Schema.optional(Schema.Unknown)
});
export type Validation = typeof Validation.Type;

export const Lifecycle = Schema.Struct({
	phase: Schema.String,
	message: maybe(Schema.String),
	config_digest: maybe(Schema.String),
	git_revision: maybe(Schema.String),
	git_dirty: maybe(Schema.Boolean),
	/** u64 seeds above 2^53 cannot be represented exactly as JSON numbers in a browser. */
	seed: maybe(Schema.Number),
	lineage: Schema.optional(Schema.Unknown),
	provenance: Schema.optional(Schema.Unknown)
});
export type Lifecycle = typeof Lifecycle.Type;

export const CheckpointWritten = Schema.Struct({
	checkpoint_id: Uuid,
	optimizer_step: Count,
	kind: Schema.String,
	bytes: Count,
	duration_ms: Count,
	resume_verified: Schema.Boolean
});
export type CheckpointWritten = typeof CheckpointWritten.Type;

export const Failure = Schema.Struct({ message: Schema.String });

export const JobProgress = Schema.Struct({
	job_id: Uuid,
	phase: Schema.String,
	completed_units: maybe(Count),
	total_units: maybe(Count),
	message: maybe(Schema.String)
});
export type JobProgress = typeof JobProgress.Type;

export const RecurrenceDiagnostics = Schema.Struct({
	optimizer_step: Count,
	loop_count: Count,
	iterations: Schema.Array(Schema.Struct({ iteration: Count, rel_l2_delta: Real, cosine: Real }))
});
export type RecurrenceDiagnostics = typeof RecurrenceDiagnostics.Type;

export const Stress = Schema.Struct({
	attempted_step: Count,
	status: Schema.String,
	lr_multiplier: Real,
	loss_nats: maybe(Real),
	loss_median_nats: maybe(Real),
	loss_spike: maybe(Schema.Boolean),
	loss_spikes: Count,
	gradient_norm: maybe(Real)
});
export type Stress = typeof Stress.Type;

const Candidate = Schema.Struct({ token_id: Count, logit: Real, probability: Real });
export type Candidate = typeof Candidate.Type;

/** Generation frames on the `samples` stream (one `sample` event per frame). */
const SampleBase = {
	session_id: Uuid,
	checkpoint_id: Uuid,
	comparison_index: Count,
	optimizer_step: Count,
	loop_count: maybe(Count)
};
export const SampleFrame = Schema.Union([
	Schema.Struct({
		...SampleBase,
		event: Schema.Literal('start'),
		outside_training_depth: Schema.Boolean,
		prompt_token_ids: Schema.Array(Count)
	}),
	Schema.Struct({
		...SampleBase,
		event: Schema.Literal('token'),
		index: Count,
		selected: Candidate,
		log_probability: Real,
		candidates: Schema.Array(Candidate),
		text: Schema.String
	}),
	Schema.Struct({ ...SampleBase, event: Schema.Literal('flush'), text: Schema.String }),
	Schema.Struct({
		...SampleBase,
		event: Schema.Literal('stop'),
		stop_reason: Schema.String,
		generated_token_ids: Schema.Array(Count),
		logprob_mean: maybe(Real),
		first_token_latency_us: maybe(Count),
		elapsed_us: Count,
		tokens_per_second: maybe(Real),
		cache_bytes: Count
	})
]);
export type SampleFrame = typeof SampleFrame.Type;

export const Inspect = Schema.Struct({
	kind: Schema.String,
	logical_layer: maybe(Schema.String),
	iteration: maybe(Count),
	summary: Schema.Struct({
		checkpoint_id: Uuid,
		physical_block: maybe(Count),
		data: Schema.Unknown
	})
});
export type Inspect = typeof Inspect.Type;

type Decoders = {
	train_step: TrainStep;
	validation: Validation;
	lifecycle: Lifecycle;
	checkpoint: CheckpointWritten;
	failure: typeof Failure.Type;
	job_progress: JobProgress;
	recurrence_diagnostics: RecurrenceDiagnostics;
	stress: Stress;
	sample: SampleFrame;
	inspect: Inspect;
};
export type TypedEvent = {
	[K in keyof Decoders]: { type: K; envelope: TelemetryEnvelope; payload: Decoders[K] };
}[keyof Decoders];

export type DecodedEvent =
	| TypedEvent
	| { type: 'other'; envelope: TelemetryEnvelope }
	| { type: 'invalid'; envelope: TelemetryEnvelope; error: string };

const decodeAs = <S extends Schema.Top & { readonly DecodingServices: never }>(
	schema: S,
	envelope: TelemetryEnvelope,
	typed: (payload: S['Type']) => TypedEvent
): DecodedEvent => {
	const exit = Schema.decodeUnknownExit(schema)(envelope.payload, { errors: 'all' });
	return Exit.isFailure(exit)
		? { type: 'invalid', envelope, error: String(exit.cause) }
		: typed(exit.value);
};

/** Decode the payload selected by `kind`; never throws and never drops the envelope. */
export const decodePayload = (envelope: TelemetryEnvelope): DecodedEvent => {
	switch (envelope.kind) {
		case 'train_step':
			return decodeAs(TrainStep, envelope, (payload) => ({ type: 'train_step', envelope, payload }));
		case 'validation':
			return decodeAs(Validation, envelope, (payload) => ({ type: 'validation', envelope, payload }));
		case 'lifecycle':
			return decodeAs(Lifecycle, envelope, (payload) => ({ type: 'lifecycle', envelope, payload }));
		case 'checkpoint':
			return decodeAs(CheckpointWritten, envelope, (payload) => ({ type: 'checkpoint', envelope, payload }));
		case 'failure':
			return decodeAs(Failure, envelope, (payload) => ({ type: 'failure', envelope, payload }));
		case 'job_progress':
			return decodeAs(JobProgress, envelope, (payload) => ({ type: 'job_progress', envelope, payload }));
		case 'recurrence_diagnostics':
			return decodeAs(RecurrenceDiagnostics, envelope, (payload) => ({
				type: 'recurrence_diagnostics',
				envelope,
				payload
			}));
		case 'stress':
			return decodeAs(Stress, envelope, (payload) => ({ type: 'stress', envelope, payload }));
		case 'sample':
			return decodeAs(SampleFrame, envelope, (payload) => ({ type: 'sample', envelope, payload }));
		case 'inspect':
			return decodeAs(Inspect, envelope, (payload) => ({ type: 'inspect', envelope, payload }));
		default:
			return { type: 'other', envelope };
	}
};
