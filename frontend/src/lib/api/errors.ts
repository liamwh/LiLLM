/**
 * Typed failures of the Studio's service boundary. Every failure keeps enough
 * context to tell the operator what happened and, where known, how to unblock it.
 */
import { Data } from 'effect';

/** The request did not produce an HTTP response (network, DNS, connection reset). */
export class TransportError extends Data.TaggedError('TransportError')<{
	readonly method: string;
	readonly path: string;
	readonly message: string;
}> {}

/** The control plane answered with a non-success status. */
export class HttpError extends Data.TaggedError('HttpError')<{
	readonly method: string;
	readonly path: string;
	readonly status: number;
	/** Stable machine code from the `{code,message,details?,request_id}` envelope. */
	readonly code: string;
	readonly message: string;
	readonly requestId: string | null;
	readonly details: unknown;
}> {}

/** A response or event did not match the schema this Studio was built against. */
export class DecodeError extends Data.TaggedError('DecodeError')<{
	readonly source: string;
	readonly message: string;
}> {}

/** A form or configuration value was rejected before any request was sent. */
export class InputError extends Data.TaggedError('InputError')<{
	readonly field: string;
	readonly message: string;
}> {}

export type ApiFailure = TransportError | HttpError | DecodeError;
export type StudioFailure = ApiFailure | InputError;

export const isStudioFailure = (error: unknown): error is StudioFailure =>
	error instanceof TransportError ||
	error instanceof HttpError ||
	error instanceof DecodeError ||
	error instanceof InputError;

/** Server error codes with an operator action that unblocks them (spec §10.2). */
const unblock: Record<string, string> = {
	worker_unavailable:
		'No fresh worker advertises this operation. Start one with `lillm worker --device cpu` against the same home, then wait for its heartbeat on Overview.',
	measurement_unavailable:
		'Electricity accounting blocks new work: record an active approval on Energy (owner) and reconcile any pending ledger entries.',
	budget_unavailable:
		'The cost cap exceeds the unheld electricity budget. Lower the cap or wait for held reservations to settle; reserve release needs the owner.',
	owner_required:
		'Owner actions are disabled on this server. Restart `lillm serve` with `--owner <identity>` to enable them.',
	idempotency_conflict:
		'This submission key was already used for a different request. Reset the form to submit a new request.',
	job_not_successful:
		'The earlier submission with this key did not complete. Reset the form to submit again under a new key.',
	lifecycle_conflict: 'The resource changed state; refresh and retry if the action still applies.',
	run_conflict:
		'The run must be registered (`lillm run create`) with exactly this recipe and be queued, or resumable from the given checkpoint.',
	checkpoint_unverified: 'Choose a checkpoint that passed verification.',
	dataset_unavailable: 'Wait for the dataset job to finish (status ready) before using it.',
	tokenizer_unavailable: 'Wait for the tokenizer job to finish (status ready) before using it.',
	export_unavailable: 'Only validated, published exports can be downloaded.',
	export_runtime_unavailable: 'The worker cannot validate this export dtype; choose f32.',
	host_denied: 'Open Studio through the loopback address `lillm serve` is bound to.',
	origin_denied: 'Cross-origin requests are refused; open Studio from the server origin.',
	rate_limit: 'The local rate limit was reached; wait a moment.',
	reader_limit: 'Too many open streams; close other Studio tabs.',
	event_gap: 'The live cursor fell behind; Studio replays from a snapshot.'
};

export const guidanceFor = (error: StudioFailure): string | null => {
	switch (error._tag) {
		case 'HttpError':
			return unblock[error.code] ?? null;
		case 'TransportError':
			return 'Studio could not reach the control plane. Check that `lillm serve` is running.';
		case 'DecodeError':
			return 'The server sent data this Studio build does not understand. Rebuild Studio against the current `lillm openapi` contract.';
		case 'InputError':
			return null;
	}
};

export const describeFailure = (error: StudioFailure): string => {
	switch (error._tag) {
		case 'HttpError':
			return `${error.status} ${error.code}: ${error.message}`;
		case 'TransportError':
			return `${error.method} ${error.path}: ${error.message}`;
		case 'DecodeError':
			return `Contract mismatch in ${error.source}: ${error.message}`;
		case 'InputError':
			return `${error.field}: ${error.message}`;
	}
};
