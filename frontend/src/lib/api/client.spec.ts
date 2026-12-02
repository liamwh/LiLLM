import { Effect, Layer, Schema } from 'effect';
import { describe, expect, it } from 'vitest';
import { ApiClient, ApiClientLive, HttpTransport } from './client';
import { Accepted, Capabilities } from './contract';
import capabilities from './fixtures/capabilities.json';

const withTransport = (handler: (url: string, init: RequestInit) => Promise<Response>) => {
	const calls: Array<{ url: string; init: RequestInit }> = [];
	const layer = ApiClientLive.pipe(
		Layer.provide(
			Layer.succeed(HttpTransport, {
				fetch: (url, init) => {
					calls.push({ url, init });
					return handler(url, init);
				}
			})
		)
	);
	const run = <A, E>(program: Effect.Effect<A, E, ApiClient>) =>
		Effect.runPromise(Effect.result(program.pipe(Effect.provide(layer))));
	return { calls, run };
};

const getCapabilities = Effect.gen(function* () {
	const api = yield* ApiClient;
	return yield* api.get('/capabilities', Capabilities);
});

describe('ApiClient', () => {
	it('decodes a typed error envelope into HttpError with its code', async () => {
		const { run } = withTransport(async () =>
			Response.json(
				{ code: 'worker_unavailable', message: 'No fresh worker', request_id: '01a236e5-a454-7138-b723-0ffe2969ca27' },
				{ status: 503 }
			)
		);
		const result = await run(getCapabilities);
		expect(result._tag).toBe('Failure');
		if (result._tag === 'Failure') {
			expect(result.failure._tag).toBe('HttpError');
			if (result.failure._tag === 'HttpError') expect(result.failure.code).toBe('worker_unavailable');
		}
	});

	it('reports a non-envelope error body as unexpected_response', async () => {
		const { run } = withTransport(async () => new Response('<html>proxy</html>', { status: 502 }));
		const result = await run(getCapabilities);
		expect(result._tag === 'Failure' && result.failure._tag === 'HttpError' && result.failure.code).toBe(
			'unexpected_response'
		);
	});

	it('turns a 200 response that violates the schema into DecodeError', async () => {
		const { run } = withTransport(async () => Response.json({ ...capabilities, cpu_job_kinds: 'all' }));
		const result = await run(getCapabilities);
		expect(result._tag === 'Failure' && result.failure._tag).toBe('DecodeError');
	});

	it('retries an idempotent GET after a transport failure', async () => {
		let attempts = 0;
		const { run } = withTransport(async () => {
			attempts += 1;
			if (attempts === 1) throw new TypeError('connection reset');
			return Response.json(capabilities);
		});
		const result = await run(getCapabilities);
		expect(result._tag).toBe('Success');
		expect(attempts).toBe(2);
	});

	it('never retries a POST without an idempotency key', async () => {
		const { run, calls } = withTransport(async () => {
			throw new TypeError('connection reset');
		});
		const post = Effect.gen(function* () {
			const api = yield* ApiClient;
			return yield* api.post('/jobs/x/cancel', Schema.Unknown, { body: { reason: 'r' } });
		});
		const result = await run(post);
		expect(result._tag === 'Failure' && result.failure._tag).toBe('TransportError');
		expect(calls).toHaveLength(1);
	});

	it('sends the Idempotency-Key and retries a keyed submission', async () => {
		let attempts = 0;
		const { run, calls } = withTransport(async () => {
			attempts += 1;
			if (attempts === 1) throw new TypeError('connection reset');
			return Response.json(
				{ id: '01a236dc-089a-75aa-a754-4f8a3d951c83', status: 'queued', status_url: '/api/v1/jobs/01a236dc-089a-75aa-a754-4f8a3d951c83' },
				{ status: 202 }
			);
		});
		const submit = Effect.gen(function* () {
			const api = yield* ApiClient;
			return yield* api.post('/jobs', Accepted, { body: { kind: 'download_dataset' }, idempotencyKey: 'studio-1' });
		});
		const result = await run(submit);
		expect(result._tag).toBe('Success');
		expect(calls.map((call) => new Headers(call.init.headers).get('idempotency-key'))).toEqual(['studio-1', 'studio-1']);
	});
});
