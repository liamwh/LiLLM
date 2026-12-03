/**
 * Live telemetry of one run or job, fed by the durable event stream.
 *
 * Events are decoded per kind and appended in animation-frame batches so a fast
 * stream does not re-render on every event. Arrays are replaced, not mutated
 * (`$state.raw`), which keeps chart updates cheap. Nothing is discarded silently:
 * unmodelled kinds are kept as `other`, malformed payloads as `invalid`.
 */
import type { TelemetryEnvelope } from '#lib/api/contract.js';
import type { DecodeError } from '#lib/api/errors.js';
import { fork } from '#lib/api/runtime.js';
import { subscribe, type StreamStatus, type StreamTarget } from '#lib/api/sse.js';
import {
	decodePayload,
	type CheckpointWritten,
	type DecodedEvent,
	type Lifecycle,
	type RecurrenceDiagnostics,
	type SampleFrame,
	type Stress,
	type TrainStep,
	type Validation
} from '#lib/api/telemetry.js';

export interface At<T> {
	readonly envelope: TelemetryEnvelope;
	readonly payload: T;
}

/** Raw events retained for the event log; typed series are kept in full. */
const RAW_LIMIT = 5000;

export class RunTelemetry {
	status = $state.raw<StreamStatus>({ state: 'connecting' });
	steps = $state.raw<At<TrainStep>[]>([]);
	validations = $state.raw<At<Validation>[]>([]);
	checkpoints = $state.raw<At<CheckpointWritten>[]>([]);
	lifecycle = $state.raw<At<Lifecycle>[]>([]);
	failures = $state.raw<At<{ message: string }>[]>([]);
	stress = $state.raw<At<Stress>[]>([]);
	recurrence = $state.raw<At<RecurrenceDiagnostics>[]>([]);
	samples = $state.raw<At<SampleFrame>[]>([]);
	raw = $state.raw<DecodedEvent[]>([]);
	invalid = $state.raw<Extract<DecodedEvent, { type: 'invalid' }>[]>([]);
	decodeErrors = $state.raw<DecodeError[]>([]);
	received = $state(0);
	lastEventAt = $state<string | null>(null);

	#pending: DecodedEvent[] = [];
	#frame: number | null = null;

	connect(target: StreamTarget): () => void {
		const stop = fork(
			subscribe(target, {
				onEvents: (events) => this.#enqueue(events),
				onStatus: (status) => (this.status = status),
				onDecodeError: (error) => (this.decodeErrors = [...this.decodeErrors.slice(-49), error])
			})
		);
		return () => {
			stop();
			if (this.#frame !== null) cancelAnimationFrame(this.#frame);
			this.#frame = null;
		};
	}

	#enqueue(events: readonly TelemetryEnvelope[]) {
		for (const event of events) this.#pending.push(decodePayload(event));
		this.#frame ??= requestAnimationFrame(() => this.#flush());
	}

	#flush() {
		this.#frame = null;
		const batch = this.#pending;
		this.#pending = [];
		if (batch.length === 0) return;
		const add = {
			steps: [] as At<TrainStep>[],
			validations: [] as At<Validation>[],
			checkpoints: [] as At<CheckpointWritten>[],
			lifecycle: [] as At<Lifecycle>[],
			failures: [] as At<{ message: string }>[],
			stress: [] as At<Stress>[],
			recurrence: [] as At<RecurrenceDiagnostics>[],
			samples: [] as At<SampleFrame>[],
			invalid: [] as Extract<DecodedEvent, { type: 'invalid' }>[]
		};
		for (const event of batch) {
			switch (event.type) {
				case 'train_step':
					add.steps.push(event);
					break;
				case 'validation':
					add.validations.push(event);
					break;
				case 'checkpoint':
					add.checkpoints.push(event);
					break;
				case 'lifecycle':
					add.lifecycle.push(event);
					break;
				case 'failure':
					add.failures.push(event);
					break;
				case 'stress':
					add.stress.push(event);
					break;
				case 'recurrence_diagnostics':
					add.recurrence.push(event);
					break;
				case 'sample':
					add.samples.push(event);
					break;
				case 'invalid':
					add.invalid.push(event);
					break;
				default:
					break;
			}
		}
		if (add.steps.length) this.steps = [...this.steps, ...add.steps];
		if (add.validations.length) this.validations = [...this.validations, ...add.validations];
		if (add.checkpoints.length) this.checkpoints = [...this.checkpoints, ...add.checkpoints];
		if (add.lifecycle.length) this.lifecycle = [...this.lifecycle, ...add.lifecycle];
		if (add.failures.length) this.failures = [...this.failures, ...add.failures];
		if (add.stress.length) this.stress = [...this.stress, ...add.stress];
		if (add.recurrence.length) this.recurrence = [...this.recurrence, ...add.recurrence];
		if (add.samples.length) this.samples = [...this.samples, ...add.samples];
		if (add.invalid.length) this.invalid = [...this.invalid, ...add.invalid];
		const raw = [...this.raw, ...batch];
		this.raw = raw.length > RAW_LIMIT ? raw.slice(-RAW_LIMIT) : raw;
		this.received += batch.length;
		this.lastEventAt = batch.at(-1)?.envelope.timestamp ?? this.lastEventAt;
	}
}

export const describeStatus = (status: StreamStatus): string => {
	switch (status.state) {
		case 'connecting':
			return 'Connecting to the event stream…';
		case 'replaying':
			return `Replaying recorded events (${status.received} received, watermark ${status.watermark})`;
		case 'live':
			return 'Live';
		case 'waiting':
			return `Waiting for the first event: ${status.message}`;
		case 'reconnecting':
			return `Reconnecting in ${(status.delayMs / 1000).toFixed(1)} s (${status.reason})`;
		case 'failed':
			return `Stream stopped: ${status.error.message}`;
	}
};
