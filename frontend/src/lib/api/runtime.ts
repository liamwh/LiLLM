/**
 * Application runtime: the browser transport, the API client and stream settings.
 * Components never call fetch; they run Effect programs through these helpers.
 */
import { Effect, Fiber, Layer, ManagedRuntime } from 'effect';
import { ApiClient, ApiClientLive, BrowserTransport, HttpTransport } from './client';
import { EventStreamConfig, EventStreamDefaults } from './sse';

const StudioLive = Layer.mergeAll(ApiClientLive, EventStreamDefaults).pipe(Layer.provideMerge(BrowserTransport));

export const runtime = ManagedRuntime.make(StudioLive);

export type Services = ApiClient | HttpTransport | EventStreamConfig;

export type Outcome<A, E> = { readonly ok: true; readonly value: A } | { readonly ok: false; readonly error: E };

/** Run a program to a typed outcome; the promise never rejects with a domain failure. */
export const runOutcome = <A, E>(program: Effect.Effect<A, E, Services>): Promise<Outcome<A, E>> =>
	runtime.runPromise(
		program.pipe(
			Effect.match({
				onFailure: (error): Outcome<A, E> => ({ ok: false, error }),
				onSuccess: (value): Outcome<A, E> => ({ ok: true, value })
			})
		)
	);

/** Start a long-lived program; call the result to interrupt it (aborting its requests). */
export const fork = (program: Effect.Effect<void, never, Services>): (() => void) => {
	const fiber = runtime.runFork(program);
	return () => {
		runtime.runFork(Fiber.interrupt(fiber));
	};
};
