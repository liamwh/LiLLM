/**
 * HTTP boundary to the same-origin `/api/v1` control plane.
 *
 * The transport (fetch) is a service so tests inject a fake. Requests carry the
 * fiber's AbortSignal, so interrupting a fiber cancels its HTTP request. Only
 * idempotent requests are retried: GETs, and POSTs that carry an Idempotency-Key.
 */
import { Context, Duration, Effect, Layer, Schedule, Schema } from 'effect';
import { ErrorBody } from './contract';
import { DecodeError, HttpError, TransportError, type ApiFailure } from './errors';

export const API_BASE = '/api/v1';

export class HttpTransport extends Context.Service<
	HttpTransport,
	{ readonly fetch: (url: string, init: RequestInit) => Promise<Response> }
>()('lillm/HttpTransport') {}

export const BrowserTransport = Layer.succeed(HttpTransport, {
	fetch: (url, init) => globalThis.fetch(url, init)
});

type Query = Record<string, string | number | boolean | null | undefined>;

export interface RequestOptions {
	readonly query?: Query;
	readonly body?: unknown;
	/** Sent as `Idempotency-Key`; makes a POST safe to retry after transport loss. */
	readonly idempotencyKey?: string;
}

type Decoder = Schema.Top & { readonly DecodingServices: never };

export const url = (path: string, query?: Query): string => {
	const params = new URLSearchParams();
	for (const [key, value] of Object.entries(query ?? {})) {
		if (value !== null && value !== undefined) params.set(key, String(value));
	}
	const search = params.toString();
	return `${API_BASE}${path}${search ? `?${search}` : ''}`;
};

const decodeJson = Schema.decodeUnknownEffect(Schema.fromJsonString(Schema.Unknown));

/** Convert a non-2xx response into the typed error envelope, tolerating non-JSON bodies. */
export const httpError = (method: string, path: string, status: number, text: string) =>
	decodeJson(text).pipe(
		Effect.flatMap(Schema.decodeUnknownEffect(ErrorBody)),
		Effect.match({
			onFailure: () =>
				new HttpError({
					method,
					path,
					status,
					code: 'unexpected_response',
					message: text.slice(0, 200) || `HTTP ${status}`,
					requestId: null,
					details: null
				}),
			onSuccess: (body) =>
				new HttpError({
					method,
					path,
					status,
					code: body.code,
					message: body.message,
					requestId: body.request_id,
					details: body.details ?? null
				})
		})
	);

const retryable = (error: ApiFailure) =>
	error._tag === 'TransportError' || (error._tag === 'HttpError' && error.status === 429);

const request = <S extends Decoder>(
	method: 'GET' | 'POST',
	path: string,
	schema: S,
	options: RequestOptions = {}
): Effect.Effect<S['Type'], ApiFailure, HttpTransport> =>
	Effect.gen(function* () {
		const transport = yield* HttpTransport;
		const headers: Record<string, string> = { accept: 'application/json' };
		if (options.body !== undefined) headers['content-type'] = 'application/json';
		if (options.idempotencyKey) headers['idempotency-key'] = options.idempotencyKey;
		const target = url(path, options.query);
		const response = yield* Effect.tryPromise({
			try: (signal) =>
				transport.fetch(target, {
					method,
					headers,
					signal,
					body: options.body === undefined ? undefined : JSON.stringify(options.body),
					credentials: 'same-origin'
				}),
			catch: (cause) => new TransportError({ method, path, message: String(cause) })
		});
		const text = yield* Effect.tryPromise({
			try: () => response.text(),
			catch: (cause) => new TransportError({ method, path, message: `body read failed: ${String(cause)}` })
		});
		if (!response.ok) return yield* Effect.flip(httpError(method, path, response.status, text));
		return yield* decodeJson(text).pipe(
			Effect.flatMap((json) => Schema.decodeUnknownEffect(schema)(json, { errors: 'all' })),
			Effect.mapError((error) => new DecodeError({ source: `${method} ${path}`, message: String(error) }))
		);
	}).pipe(
		Effect.retry({
			while: (error: ApiFailure) => retryable(error) && (method === 'GET' || Boolean(options.idempotencyKey)),
			schedule: Schedule.exponential(Duration.millis(250), 2),
			times: 3
		})
	);

export class ApiClient extends Context.Service<
	ApiClient,
	{
		readonly get: <S extends Decoder>(
			path: string,
			schema: S,
			query?: Query
		) => Effect.Effect<S['Type'], ApiFailure>;
		readonly post: <S extends Decoder>(
			path: string,
			schema: S,
			options?: RequestOptions
		) => Effect.Effect<S['Type'], ApiFailure>;
	}
>()('lillm/ApiClient') {}

export const ApiClientLive = Layer.effect(
	ApiClient,
	Effect.gen(function* () {
		const transport = yield* HttpTransport;
		const provide = Effect.provideService(HttpTransport, transport);
		return {
			get: (path, schema, query) => provide(request('GET', path, schema, { query })),
			post: (path, schema, options) => provide(request('POST', path, schema, options))
		};
	})
);
