/**
 * Durable event subscription: `/events` SSE with replay and reconnection (spec §9.2, A21).
 *
 * - The cursor is the server's event id `<attempt_uuid>:<sequence>`; it is sent as
 *   `Last-Event-ID` on reconnect, so a reconnect never restarts or duplicates work.
 * - A 409 `event_gap` or a `resync` event switches to paged `/events/snapshot`
 *   replay before reconnecting; a new attempt (resume) replays from its start.
 * - `full` replay backfills the whole attempt from snapshots before going live.
 * - Silence longer than `idleTimeout` (the server heartbeats every 10 s) is treated
 *   as a dead connection. Reconnects back off exponentially.
 * - Events are decoded with Effect Schema; malformed events are reported, not dropped.
 *
 * The program runs until its fiber is interrupted; interruption aborts the request.
 */
import { Context, Duration, Effect, Layer, Option, Schema } from 'effect';
import { GapDetails, Resync, Snapshot, TelemetryEnvelope, type StreamName } from './contract';
import { API_BASE, HttpTransport, httpError, url } from './client';
import { DecodeError, HttpError, TransportError, type ApiFailure } from './errors';

export interface StreamTarget {
	readonly runId?: string;
	readonly jobId?: string;
	readonly stream: StreamName;
	/** `full`: backfill the whole attempt first. `recent`: the server's last 512 events. */
	readonly replay: 'full' | 'recent';
}

export type StreamStatus =
	| { readonly state: 'connecting' }
	| { readonly state: 'replaying'; readonly received: number; readonly watermark: number }
	| { readonly state: 'live' }
	| { readonly state: 'waiting'; readonly message: string }
	| { readonly state: 'reconnecting'; readonly delayMs: number; readonly reason: string }
	| { readonly state: 'failed'; readonly error: ApiFailure };

export interface StreamHandlers {
	readonly onEvents: (events: readonly TelemetryEnvelope[]) => void;
	readonly onStatus: (status: StreamStatus) => void;
	readonly onDecodeError: (error: DecodeError) => void;
}

export class EventStreamConfig extends Context.Service<
	EventStreamConfig,
	{
		readonly initialDelay: Duration.Duration;
		readonly maxDelay: Duration.Duration;
		readonly idleTimeout: Duration.Duration;
		readonly jitter: number;
	}
>()('lillm/EventStreamConfig') {}

export const EventStreamDefaults = Layer.succeed(EventStreamConfig, {
	initialDelay: Duration.millis(500),
	maxDelay: Duration.seconds(15),
	idleTimeout: Duration.seconds(30),
	jitter: 0.2
});

// ---- SSE wire parser ---------------------------------------------------------

export interface SseMessage {
	readonly event: string;
	readonly data: string;
	readonly id: string | null;
}

/** Incremental `text/event-stream` parser (WHATWG HTML §9.2.6). Comments are skipped. */
export class SseParser {
	#buffer = '';
	#event = '';
	#data: string[] = [];
	#id: string | null = null;

	push(chunk: string): SseMessage[] {
		this.#buffer += chunk;
		const messages: SseMessage[] = [];
		let newline = this.#buffer.search(/\r\n|\r|\n/);
		while (newline >= 0) {
			const line = this.#buffer.slice(0, newline);
			const width = this.#buffer.startsWith('\r\n', newline) ? 2 : 1;
			// A lone trailing \r may be the first half of \r\n; wait for more input.
			if (this.#buffer[newline] === '\r' && newline + 1 === this.#buffer.length) break;
			this.#buffer = this.#buffer.slice(newline + width);
			const message = this.#line(line);
			if (message) messages.push(message);
			newline = this.#buffer.search(/\r\n|\r|\n/);
		}
		return messages;
	}

	#line(line: string): SseMessage | null {
		if (line === '') {
			if (this.#data.length === 0) {
				this.#event = '';
				return null;
			}
			const message = { event: this.#event || 'message', data: this.#data.join('\n'), id: this.#id };
			this.#event = '';
			this.#data = [];
			return message;
		}
		if (line.startsWith(':')) return null;
		const colon = line.indexOf(':');
		const field = colon < 0 ? line : line.slice(0, colon);
		const value = colon < 0 ? '' : line.slice(colon + 1).replace(/^ /, '');
		if (field === 'event') this.#event = value;
		else if (field === 'data') this.#data.push(value);
		else if (field === 'id' && !value.includes('\0')) this.#id = value;
		return null;
	}
}

// ---- Cursor -----------------------------------------------------------------

export interface Cursor {
	readonly attempt: string;
	readonly sequence: number;
}

export const formatCursor = (cursor: Cursor) => `${cursor.attempt}:${cursor.sequence}`;

const decodeJson = Schema.decodeUnknownEffect(Schema.fromJsonString(Schema.Unknown));
const decodeAs = <S extends Schema.Top & { readonly DecodingServices: never }>(schema: S, text: string, source: string) =>
	decodeJson(text).pipe(
		Effect.flatMap((json) => Schema.decodeUnknownEffect(schema)(json, { errors: 'all' })),
		Effect.mapError((error) => new DecodeError({ source, message: String(error) }))
	);

const snapshotAttempt = (snapshotUrl: string) =>
	new URL(snapshotUrl, 'http://studio.invalid').searchParams.get('attempt_id');

// ---- Program ----------------------------------------------------------------

/** Subscribe until interrupted. Never fails: terminal errors surface as `failed` status. */
export const subscribe = (target: StreamTarget, handlers: StreamHandlers) =>
	Effect.gen(function* () {
		const transport = yield* HttpTransport;
		const config = yield* EventStreamConfig;
		let cursor: Cursor | null = null;
		let failures = 0;

		const accept = (events: readonly TelemetryEnvelope[]) => {
			const fresh = events.filter(
				(event) =>
					cursor === null || event.attempt_id !== cursor.attempt || event.sequence > cursor.sequence
			);
			const last = fresh.at(-1);
			if (last) cursor = { attempt: last.attempt_id, sequence: last.sequence };
			if (fresh.length > 0) handlers.onEvents(fresh);
		};

		const get = (path: string, headers: Record<string, string>, signal?: AbortSignal) =>
			Effect.tryPromise({
				try: (fiberSignal) =>
					transport.fetch(path, { method: 'GET', headers, signal: signal ?? fiberSignal, credentials: 'same-origin' }),
				catch: (cause) => new TransportError({ method: 'GET', path, message: String(cause) })
			});

		const readText = (response: Response, path: string) =>
			Effect.tryPromise({
				try: () => response.text(),
				catch: (cause) => new TransportError({ method: 'GET', path, message: String(cause) })
			});

		/** Page `/events/snapshot` from the cursor up to the watermark. */
		const replay = (snapshotPath: string) =>
			Effect.gen(function* () {
				const attempt = snapshotAttempt(snapshotPath);
				let after = cursor && (attempt === null || cursor.attempt === attempt) ? cursor.sequence : 0;
				let received = 0;
				for (;;) {
					const page = new URL(snapshotPath, 'http://studio.invalid');
					page.searchParams.set('after', String(after));
					page.searchParams.set('limit', '512');
					const path = `${page.pathname}${page.search}`;
					const response = yield* get(path, { accept: 'application/json' });
					const text = yield* readText(response, path);
					if (!response.ok) return yield* Effect.flip(httpError('GET', path, response.status, text));
					const snapshot = yield* decodeAs(Snapshot, text, 'GET /events/snapshot');
					if (attempt !== null && cursor !== null && cursor.attempt !== attempt) cursor = null;
					accept(snapshot.items);
					received += snapshot.items.length;
					handlers.onStatus({ state: 'replaying', received, watermark: snapshot.stream_watermark });
					const last = snapshot.items.at(-1);
					if (last && cursor === null) cursor = { attempt: last.attempt_id, sequence: last.sequence };
					if (snapshot.next_after <= after || snapshot.next_after >= snapshot.stream_watermark) {
						if (cursor !== null && snapshot.next_after > cursor.sequence) {
							cursor = { attempt: cursor.attempt, sequence: snapshot.next_after };
						}
						return;
					}
					after = snapshot.next_after;
				}
			});

		const selector = {
			run_id: target.runId,
			job_id: target.jobId,
			stream: target.stream
		};

		/**
		 * One SSE connection; completes when the server closes or a resync is required.
		 * The controller outlives the fetch promise, so interrupting the subscription
		 * aborts the request itself, not only its body reader.
		 */
		const connect = Effect.acquireUseRelease(
			Effect.sync(() => new AbortController()),
			(controller) =>
				Effect.gen(function* () {
					handlers.onStatus({ state: 'connecting' });
					const path = url('/events', selector);
					const headers: Record<string, string> = { accept: 'text/event-stream' };
					if (cursor) headers['last-event-id'] = formatCursor(cursor);
					const response = yield* get(path, headers, controller.signal);
					if (!response.ok) {
						const text = yield* readText(response, path);
						return yield* Effect.flip(httpError('GET', path, response.status, text));
					}
					const body = response.body;
					if (!body) return yield* new TransportError({ method: 'GET', path, message: 'empty event stream body' });
					handlers.onStatus({ state: 'live' });
					failures = 0;
					const parser = new SseParser();
					const decoder = new TextDecoder();
					yield* Effect.acquireUseRelease(
						Effect.sync(() => body.getReader()),
						(reader) =>
							Effect.gen(function* () {
								for (;;) {
									const chunk = yield* Effect.tryPromise({
										try: () => reader.read(),
										catch: (cause) => new TransportError({ method: 'GET', path, message: String(cause) })
									}).pipe(Effect.timeoutOption(config.idleTimeout));
									if (Option.isNone(chunk)) {
										return yield* new TransportError({ method: 'GET', path, message: 'no heartbeat within the idle timeout' });
									}
									if (chunk.value.done) return;
									const batch: TelemetryEnvelope[] = [];
									for (const message of parser.push(decoder.decode(chunk.value.value, { stream: true }))) {
										if (message.event === 'telemetry') {
											const decoded = yield* decodeAs(TelemetryEnvelope, message.data, `SSE telemetry ${message.id ?? ''}`).pipe(
												Effect.match({
													onFailure: (error) => {
														handlers.onDecodeError(error);
														return null;
													},
													onSuccess: (event) => event
												})
											);
											if (decoded) batch.push(decoded);
										} else if (message.event === 'resync') {
											accept(batch);
											const resync = yield* decodeAs(Resync, message.data, 'SSE resync');
											yield* replay(resync.snapshot_url);
											return;
										}
									}
									accept(batch);
								}
							}),
						// Teardown only: the connection is being discarded, so a failed cancel has no consumer.
						(reader) => Effect.tryPromise(() => reader.cancel()).pipe(Effect.ignore)
					);
				}),
			(controller) => Effect.sync(() => controller.abort())
		);

		const delayFor = (attempt: number) => {
			const base = Math.min(
				Duration.toMillis(config.maxDelay),
				Duration.toMillis(config.initialDelay) * 2 ** Math.min(attempt, 16)
			);
			return Math.round(base * (1 - config.jitter + Math.random() * 2 * config.jitter));
		};

		const backoff = (reason: string) =>
			Effect.gen(function* () {
				const delayMs = delayFor(failures);
				failures += 1;
				handlers.onStatus({ state: 'reconnecting', delayMs, reason });
				yield* Effect.sleep(Duration.millis(delayMs));
			});

		const initial = target.replay === 'full' ? `${API_BASE}/events/snapshot?${new URLSearchParams(
			Object.entries(selector).flatMap(([key, value]) => (value === undefined ? [] : [[key, value]]))
		).toString()}` : null;
		let needsBackfill = initial !== null;

		const attemptOnce = Effect.gen(function* () {
			if (needsBackfill && initial) {
				yield* replay(initial);
				needsBackfill = false;
			}
			yield* connect;
		}).pipe(Effect.match({ onFailure: (error: ApiFailure) => error, onSuccess: () => null }));

		for (;;) {
			const error = yield* attemptOnce;
			if (error === null) {
				yield* backoff('stream closed by server');
				continue;
			}
			if (error instanceof HttpError && error.code === 'event_gap') {
				const details = Schema.decodeUnknownOption(GapDetails)(error.details);
				const replayed = yield* replay(
					Option.isSome(details) ? details.value.snapshot_url : initial ?? url('/events/snapshot', selector)
				).pipe(Effect.match({ onFailure: () => false, onSuccess: () => true }));
				if (!replayed) yield* backoff('snapshot replay failed');
				continue;
			}
			if (error instanceof HttpError && error.status === 404) {
				handlers.onStatus({ state: 'waiting', message: error.message });
				yield* Effect.sleep(Duration.millis(Math.max(1000, delayFor(Math.min(failures, 3)))));
				continue;
			}
			if (error instanceof HttpError && (error.status === 400 || error.status === 422)) {
				handlers.onStatus({ state: 'failed', error });
				return;
			}
			if (error instanceof DecodeError) handlers.onDecodeError(error);
			yield* backoff(error.message);
		}
	});
