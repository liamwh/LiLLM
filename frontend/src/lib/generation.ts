/**
 * Generation requests and their streamed frames (`sample` events on a generate job's
 * `samples` stream). Each request is a new session: changing depth or settings never
 * reuses an earlier cache.
 */
import type { SampleFrame } from './api/telemetry.js';
import type { At } from './telemetry/run-telemetry.svelte.js';

export interface Sampling {
	readonly mode: 'greedy' | 'stochastic';
	readonly temperature: number;
	readonly topK: number | null;
	readonly topP: number | null;
	readonly seed: number;
	readonly repetitionPenalty: number;
	readonly repetitionWindow: number;
}

export interface GenerationSettings {
	readonly maxNewTokens: number;
	readonly reportCandidates: number;
	readonly loopCount: number | null;
	readonly cachedPrefix: boolean;
	readonly sampling: Sampling;
}

/** `generation_json` as the worker's `GenerationConfig` expects it. */
export const generationJson = (settings: GenerationSettings) => ({
	max_new_tokens: settings.maxNewTokens,
	report_candidates: settings.reportCandidates,
	loop_count: settings.loopCount,
	prefix: settings.cachedPrefix ? { mode: 'cached', max_cache_bytes: 64 * 1024 * 1024 } : { mode: 'full' },
	sampling: {
		selection:
			settings.sampling.mode === 'greedy'
				? { mode: 'greedy' }
				: {
						mode: 'stochastic',
						temperature: settings.sampling.temperature,
						top_k: settings.sampling.topK,
						top_p: settings.sampling.topP
					},
		seed: settings.sampling.seed,
		repetition_penalty: settings.sampling.repetitionPenalty,
		repetition_window: settings.sampling.repetitionWindow
	}
});

type Token = Extract<SampleFrame, { event: 'token' }>;
type Stop = Extract<SampleFrame, { event: 'stop' }>;
type Start = Extract<SampleFrame, { event: 'start' }>;

export interface Output {
	readonly index: number;
	readonly checkpointId: string;
	readonly start: Start | null;
	readonly tokens: Token[];
	readonly text: string;
	readonly stop: Stop | null;
}

/** Group frames by comparison index; text is the ordered concatenation of token and flush deltas. */
export const outputs = (frames: readonly At<SampleFrame>[]): Output[] => {
	const byIndex = new Map<number, { checkpointId: string; start: Start | null; tokens: Token[]; text: string[]; stop: Stop | null }>();
	for (const { payload } of frames) {
		const entry = byIndex.get(payload.comparison_index) ?? {
			checkpointId: payload.checkpoint_id,
			start: null,
			tokens: [],
			text: [],
			stop: null
		};
		if (payload.event === 'start') entry.start = payload;
		else if (payload.event === 'token') {
			entry.tokens.push(payload);
			entry.text.push(payload.text);
		} else if (payload.event === 'flush') entry.text.push(payload.text);
		else entry.stop = payload;
		byIndex.set(payload.comparison_index, entry);
	}
	return [...byIndex.entries()]
		.sort(([a], [b]) => a - b)
		.map(([index, entry]) => ({ index, checkpointId: entry.checkpointId, start: entry.start, tokens: entry.tokens, text: entry.text.join(''), stop: entry.stop }));
};
