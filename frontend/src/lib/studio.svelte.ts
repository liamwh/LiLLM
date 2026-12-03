/**
 * Control-plane status shared by every page: capabilities (worker, devices, job kinds,
 * measurement approval) and the electricity ledger summary, polled by the layout.
 */
import { createContext } from 'svelte';
import type { Capabilities, EnergyStatus, Operation } from './api/contract';
import type { Remote } from './api/remote.svelte';

export interface StudioStatus {
	readonly capabilities: Remote<Capabilities>;
	readonly energy: Remote<EnergyStatus>;
	/** Wall clock refreshed every second for relative times. */
	readonly now: number;
}

export const [useStudio, provideStudio] = createContext<StudioStatus>();

export type Gate = { readonly allowed: true } | { readonly allowed: false; readonly reason: string };

/**
 * Whether the server currently admits `kind` on the CPU worker. The server remains
 * authoritative; this only disables actions that would certainly be refused and says why.
 */
export const cpuGate = (capabilities: Capabilities | undefined, kind: Operation): Gate => {
	if (!capabilities) return { allowed: false, reason: 'Control-plane capabilities have not loaded yet.' };
	const health = capabilities.health;
	if (!health.worker_ready)
		return { allowed: false, reason: 'No worker is online. Start `lillm worker --device cpu` against this home.' };
	if (!capabilities.cpu_job_kinds.includes(kind))
		return { allowed: false, reason: `No fresh CPU worker advertises \`${kind}\`.` };
	if (!health.measurement_approved)
		return {
			allowed: false,
			reason: 'No active, reconciled electricity approval. An owner must record one on Energy before work is admitted.'
		};
	return { allowed: true };
};

/** A random key per submission intent; resubmitting the same form reuses it. */
export const newIdempotencyKey = (prefix: string) => `studio-${prefix}-${crypto.randomUUID()}`;

const terminal = new Set(['completed', 'failed', 'cancelled', 'budget_stopped', 'interrupted']);

/** Job and run states after which nothing more will happen without a new submission. */
export const isTerminal = (status: string) => terminal.has(status);

/** Parse a decimal euro amount with at most six places into exact micro-euros. */
export const parseEurToMicro = (text: string): number | null => {
	const match = /^\s*(\d{1,6})(?:\.(\d{1,6}))?\s*$/.exec(text);
	if (!match) return null;
	const micro = Number(match[1]) * 1_000_000 + Number((match[2] ?? '').padEnd(6, '0'));
	return micro > 0 ? micro : null;
};
