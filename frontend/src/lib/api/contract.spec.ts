import { Exit, Schema } from 'effect';
import { describe, expect, it } from 'vitest';
import * as C from './contract';
import { decodePayload } from './telemetry';
import capabilities from './fixtures/capabilities.json';
import jobs from './fixtures/jobs.json';
import runs from './fixtures/runs.json';
import checkpoints from './fixtures/checkpoints.json';
import energy from './fixtures/energy.json';
import snapshot from './fixtures/snapshot.json';
import notFound from './fixtures/error-not-found.json';

// Fixtures were captured from `lillm serve` over an isolated CPU fixture home.
const decode = <S extends Schema.Top & { readonly DecodingServices: never }>(schema: S, input: unknown) =>
	Schema.decodeUnknownExit(schema)(input, { errors: 'all' });

describe('contract decoders accept real control-plane responses', () => {
	it.each([
		['capabilities', C.Capabilities, capabilities],
		['jobs', C.JobListing, jobs],
		['runs', C.RunListing, runs],
		['checkpoints', C.CheckpointListing, checkpoints],
		['energy', C.EnergyStatus, energy],
		['snapshot', C.Snapshot, snapshot],
		['error envelope', C.ErrorBody, notFound]
	] as const)('%s', (_, schema, fixture) => {
		expect(Exit.isSuccess(decode(schema, fixture))).toBe(true);
	});

	it('decodes every recorded telemetry payload by kind without invalid events', () => {
		const events = Schema.decodeUnknownSync(C.Snapshot)(snapshot).items.map(decodePayload);
		expect(events.filter((event) => event.type === 'invalid')).toEqual([]);
		expect(events.some((event) => event.type === 'train_step')).toBe(true);
	});
});

describe('contract decoders reject malformed data', () => {
	const job = jobs.items[0];

	it('rejects an unknown job state instead of guessing', () => {
		expect(Exit.isFailure(decode(C.JobView, { ...job, status: 'paused' }))).toBe(true);
	});

	it('rejects an unknown operation in capabilities', () => {
		const bad = { ...capabilities, cpu_job_kinds: ['pretrain', 'teleport'] };
		expect(Exit.isFailure(decode(C.Capabilities, bad))).toBe(true);
	});

	it('rejects a missing required field', () => {
		const { attempt: _, ...withoutAttempt } = job;
		expect(Exit.isFailure(decode(C.JobView, withoutAttempt))).toBe(true);
	});

	it('rejects integers beyond exact JavaScript precision', () => {
		expect(Exit.isFailure(decode(C.EnergyStatus, { ...energy, charged_micro_eur: 2 ** 60 }))).toBe(true);
	});

	it('rejects malformed identifiers and timestamps', () => {
		expect(Exit.isFailure(decode(C.JobView, { ...job, id: 'not-a-uuid' }))).toBe(true);
		expect(Exit.isFailure(decode(C.JobView, { ...job, created_at: 'yesterday' }))).toBe(true);
	});

	it('marks a payload that contradicts its kind as invalid, keeping the envelope', () => {
		const event = Schema.decodeUnknownSync(C.TelemetryEnvelope)({
			...snapshot.items[0],
			kind: 'train_step',
			payload: { optimizer_step: -1 }
		});
		const decoded = decodePayload(event);
		expect(decoded.type).toBe('invalid');
		expect(decoded.envelope.sequence).toBe(event.sequence);
	});

	it('keeps kinds this build does not model as `other`', () => {
		const event = Schema.decodeUnknownSync(C.TelemetryEnvelope)({ ...snapshot.items[0], kind: 'future_kind' });
		expect(decodePayload(event).type).toBe('other');
	});
});
