/**
 * Job submission state for one form: a stable idempotency key per submission intent
 * (a retried or double-clicked submit cannot enqueue twice) and the typed outcome.
 */
import { Effect } from 'effect';
import * as api from './api/endpoints.js';
import { InputError } from './api/errors.js';
import { action } from './api/remote.svelte.js';
import { newIdempotencyKey } from './studio.svelte.js';

type Envelope = api.JobEnvelope;

export class JobSubmission {
	key = $state('');
	readonly action;

	constructor(
		readonly prefix: string,
		route: 'jobs' | 'generate' | 'inspect' = 'jobs',
		onAccepted?: () => void
	) {
		this.key = newIdempotencyKey(prefix);
		const submit = route === 'generate' ? api.submitGenerate : route === 'inspect' ? api.submitInspect : api.submitJob;
		this.action = action(
			(envelope: Envelope | InputError) =>
				envelope instanceof InputError ? Effect.fail(envelope) : submit(envelope, this.key),
			onAccepted
		);
	}

	/** Start a new submission intent with a fresh key. */
	reset() {
		this.key = newIdempotencyKey(this.prefix);
		this.action.reset();
	}
}
