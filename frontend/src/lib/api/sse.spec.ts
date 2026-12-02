import { Duration, Effect, Fiber, Layer } from 'effect';
import { describe, expect, it } from 'vitest';
import { HttpTransport } from './client';
import type { TelemetryEnvelope } from './contract';
import type { DecodeError } from './errors';
import { EventStreamConfig, SseParser, subscribe, type StreamStatus } from './sse';

const RUN = '01a236db-e84e-72be-a2a2-a018eac4c2b8';
const ATTEMPT = '01a236dc-0c27-77a2-b8e2-a37590d52686';
const NEXT_ATTEMPT = '01a236dc-ffff-7000-8000-000000000001';

const envelope = (sequence: number, attempt = ATTEMPT) => ({
	schema_version: 1,
	run_id: RUN,
	attempt_id: attempt,
	sequence,
	timestamp: '2026-12-02T13:05:20.439Z',
	elapsed_ms: sequence,
	kind: 'lifecycle',
	payload: { phase: 'started' }
});

const frame = (sequence: number, attempt = ATTEMPT) =>
	`id: ${attempt}:${sequence}\nevent: telemetry\ndata: ${JSON.stringify(envelope(sequence, attempt))}\n\n`;

interface Recorded {
	readonly url: string;
	readonly lastEventId: string | null;
	readonly signal: AbortSignal | null;
}

/** Scripted transport: each request takes the next response factory. */
const scripted = (responses: Array<(signal: AbortSignal) => Response>) => {
	const requests: Recorded[] = [];
	const layer = Layer.succeed(HttpTransport, {
		fetch: async (url, init) => {
			const headers = new Headers(init.headers);
			const signal = init.signal ?? null;
			requests.push({ url, lastEventId: headers.get('last-event-id'), signal });
			const next = responses.shift();
			if (!next || !signal) return new Response('{"code":"exhausted","message":"no script","request_id":"x"}', { status: 400 });
			return next(signal);
		}
	});
	return { requests, layer };
};

const stream = (text: string, open = false, onCancel?: () => void) => (signal: AbortSignal) =>
	new Response(
		new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(new TextEncoder().encode(text));
				if (!open) controller.close();
				else signal.addEventListener('abort', () => controller.error(new DOMException('aborted', 'AbortError')));
			},
			cancel() {
				onCancel?.();
			}
		}),
		{ headers: { 'content-type': 'text/event-stream' } }
	);

const json = (status: number, body: unknown) => () =>
	new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

const fastConfig = Layer.succeed(EventStreamConfig, {
	initialDelay: Duration.millis(1),
	maxDelay: Duration.millis(4),
	idleTimeout: Duration.millis(500),
	jitter: 0
});

const run = async (
	responses: Array<(signal: AbortSignal) => Response>,
	until: (state: { events: TelemetryEnvelope[]; statuses: StreamStatus[]; requests: Recorded[] }) => boolean,
	replay: 'full' | 'recent' = 'recent'
) => {
	const transport = scripted(responses);
	const events: TelemetryEnvelope[] = [];
	const statuses: StreamStatus[] = [];
	const decodeErrors: DecodeError[] = [];
	const program = subscribe(
		{ runId: RUN, stream: 'metrics', replay },
		{
			onEvents: (batch) => events.push(...batch),
			onStatus: (status) => statuses.push(status),
			onDecodeError: (error) => decodeErrors.push(error)
		}
	).pipe(Effect.provide(Layer.merge(transport.layer, fastConfig)));
	const fiber = Effect.runFork(program);
	const state = { events, statuses, requests: transport.requests };
	for (let waited = 0; !until(state) && waited < 2000; waited += 5) {
		const { promise, resolve } = Promise.withResolvers<void>();
		setTimeout(resolve, 5);
		await promise;
	}
	await Effect.runPromise(Fiber.interrupt(fiber));
	return { ...state, decodeErrors };
};

describe('SseParser', () => {
	it('reassembles events split across chunks, CRLF line endings and comments', () => {
		const parser = new SseParser();
		const text = `: heartbeat\r\nid: a:1\r\nevent: telemetry\r\ndata: {"x":\r\ndata: 1}\r\n\r\n`;
		const messages = [...text].flatMap((char) => parser.push(char));
		expect(messages).toEqual([{ event: 'telemetry', data: '{"x":\n1}', id: 'a:1' }]);
	});
});

describe('subscribe', () => {
	it('reconnects after the server closes, resuming from Last-Event-ID without duplicates', async () => {
		const result = await run(
			[stream(frame(1) + frame(2)), stream(frame(2) + frame(3), true)],
			({ events }) => events.length >= 3
		);
		expect(result.events.map((event) => event.sequence)).toEqual([1, 2, 3]);
		expect(result.requests[0]?.lastEventId).toBeNull();
		expect(result.requests[1]?.lastEventId).toBe(`${ATTEMPT}:2`);
		expect(result.statuses.some((status) => status.state === 'reconnecting')).toBe(true);
	});

	it('replays a gap from the snapshot, then reconnects at the watermark', async () => {
		const snapshotUrl = `/api/v1/events/snapshot?run_id=${RUN}&attempt_id=${ATTEMPT}&stream=metrics`;
		const result = await run(
			[
				stream(frame(1)),
				json(409, {
					code: 'event_gap',
					message: 'Event cursor requires a snapshot before reconnecting',
					request_id: '01a236e5-a454-7138-b723-0ffe2969ca27',
					details: { snapshot_url: snapshotUrl, stream_watermark: 900 }
				}),
				json(200, { schema_version: 1, stream_watermark: 900, next_after: 900, items: [envelope(2), envelope(900)] }),
				stream(frame(901), true)
			],
			({ events }) => events.at(-1)?.sequence === 901
		);
		expect(result.events.map((event) => event.sequence)).toEqual([1, 2, 900, 901]);
		expect(result.requests[2]?.url).toContain('after=1');
		expect(result.requests[3]?.lastEventId).toBe(`${ATTEMPT}:900`);
	});

	it('follows a resumed run into its new attempt from sequence 1', async () => {
		const snapshotUrl = `/api/v1/events/snapshot?run_id=${RUN}&attempt_id=${NEXT_ATTEMPT}&stream=metrics`;
		const result = await run(
			[
				stream(frame(7)),
				json(409, {
					code: 'event_gap',
					message: 'gap',
					request_id: '01a236e5-a454-7138-b723-0ffe2969ca27',
					details: { snapshot_url: snapshotUrl, stream_watermark: 2 }
				}),
				json(200, {
					schema_version: 1,
					stream_watermark: 2,
					next_after: 2,
					items: [envelope(1, NEXT_ATTEMPT), envelope(2, NEXT_ATTEMPT)]
				}),
				stream('', true)
			],
			({ requests }) => requests.length >= 4
		);
		expect(result.requests[2]?.url).toContain('after=0');
		expect(result.events.map((event) => `${event.attempt_id === NEXT_ATTEMPT ? 'new' : 'old'}:${event.sequence}`)).toEqual([
			'old:7',
			'new:1',
			'new:2'
		]);
		expect(result.requests[3]?.lastEventId).toBe(`${NEXT_ATTEMPT}:2`);
	});

	it('reports a malformed event as a decode error and keeps valid ones', async () => {
		const bad = `id: ${ATTEMPT}:2\nevent: telemetry\ndata: {"sequence":"two"}\n\n`;
		const result = await run([stream(frame(1) + bad + frame(3), true)], ({ events }) => events.length >= 2);
		expect(result.events.map((event) => event.sequence)).toEqual([1, 3]);
		expect(result.decodeErrors).toHaveLength(1);
	});

	it('waits while no attempt has published a stream', async () => {
		const result = await run(
			[json(404, { code: 'not_found', message: 'No attempt has published an event stream', request_id: '01a236e5-a454-7138-b723-0ffe2969ca27' })],
			({ statuses }) => statuses.some((status) => status.state === 'waiting')
		);
		expect(result.statuses.find((status) => status.state === 'waiting')).toEqual({
			state: 'waiting',
			message: 'No attempt has published an event stream'
		});
	});

	it('backfills the whole attempt from snapshots before going live in full replay mode', async () => {
		const result = await run(
			[
				json(200, { schema_version: 1, stream_watermark: 3, next_after: 2, items: [envelope(1), envelope(2)] }),
				json(200, { schema_version: 1, stream_watermark: 3, next_after: 3, items: [envelope(3)] }),
				stream(frame(4), true)
			],
			({ events }) => events.length >= 4,
			'full'
		);
		expect(result.requests[0]?.url).toContain('/events/snapshot');
		expect(result.requests[0]?.url).toContain('after=0');
		expect(result.requests[1]?.url).toContain('after=2');
		expect(result.requests[2]?.lastEventId).toBe(`${ATTEMPT}:3`);
		expect(result.events.map((event) => event.sequence)).toEqual([1, 2, 3, 4]);
	});

	it('cancels the open event stream when the subscription is interrupted', async () => {
		let cancelled = false;
		await run(
			[
				stream(frame(1), true, () => {
					cancelled = true;
				})
			],
			({ events }) => events.length >= 1
		);
		expect(cancelled).toBe(true);
	});
});
