/**
 * Rune-backed remote state for Effect programs.
 *
 * `remote` runs a program whenever its reactive inputs change and, optionally, on an
 * interval. Each run is an interruptible fiber: leaving the page or changing inputs
 * aborts the in-flight request. A failed refresh keeps the last value and marks it
 * stale instead of erasing what the operator was looking at.
 *
 * `action` wraps a mutation: one in flight at a time, typed failure, no retries
 * beyond what the client allows for idempotent requests.
 */
import { Duration, Effect } from 'effect';
import { untrack } from 'svelte';
import type { ApiFailure, StudioFailure } from './errors';
import { fork, runOutcome, type Services } from './runtime';

export interface Remote<A> {
	readonly value: A | undefined;
	readonly error: ApiFailure | null;
	/** True until the first run settles. */
	readonly loading: boolean;
	/** A later refresh failed; `value` is from an earlier success. */
	readonly stale: boolean;
	readonly updatedAt: number | null;
	refresh(): void;
}

export function remote<A>(
	program: () => Effect.Effect<A, ApiFailure, Services> | null,
	options: { readonly intervalMs?: number } = {}
): Remote<A> {
	let value = $state.raw<A | undefined>(undefined);
	let error = $state.raw<ApiFailure | null>(null);
	let loading = $state(true);
	let updatedAt = $state<number | null>(null);
	let version = $state(0);

	$effect(() => {
		version;
		const current = program();
		if (current === null) {
			value = undefined;
			error = null;
			loading = false;
			return;
		}
		loading = untrack(() => value === undefined);
		const once = current.pipe(
			Effect.match({
				onFailure: (failure) => {
					error = failure;
					loading = false;
				},
				onSuccess: (result) => {
					value = result;
					error = null;
					loading = false;
					updatedAt = Date.now();
				}
			})
		);
		const interval = options.intervalMs;
		return fork(
			interval === undefined
				? once
				: Effect.forever(Effect.andThen(once, Effect.sleep(Duration.millis(interval))))
		);
	});

	return {
		get value() {
			return value;
		},
		get error() {
			return error;
		},
		get loading() {
			return loading;
		},
		get stale() {
			return error !== null && value !== undefined;
		},
		get updatedAt() {
			return updatedAt;
		},
		refresh() {
			version += 1;
		}
	};
}

export interface Action<I, A> {
	readonly pending: boolean;
	readonly error: StudioFailure | null;
	readonly result: A | undefined;
	run(input: I): Promise<boolean>;
	reset(): void;
}

export function action<I, A>(
	program: (input: I) => Effect.Effect<A, StudioFailure, Services>,
	onSuccess?: (result: A) => void
): Action<I, A> {
	let pending = $state(false);
	let error = $state.raw<StudioFailure | null>(null);
	let result = $state.raw<A | undefined>(undefined);
	return {
		get pending() {
			return pending;
		},
		get error() {
			return error;
		},
		get result() {
			return result;
		},
		async run(input) {
			if (pending) return false;
			pending = true;
			error = null;
			const outcome = await runOutcome(program(input));
			pending = false;
			if (!outcome.ok) {
				error = outcome.error;
				return false;
			}
			result = outcome.value;
			onSuccess?.(outcome.value);
			return true;
		},
		reset() {
			error = null;
			result = undefined;
		}
	};
}
