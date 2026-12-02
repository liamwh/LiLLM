import {
	type JobState,
	type Operation,
	type SplitName as SplitNameSchema
} from '#lib/api/contract.js';

export interface Page {
	readonly limit?: number;
	readonly offset?: number;
}

export interface JobFilter extends Page {
	readonly status?: JobState;
	readonly kind?: Operation;
	readonly run_id?: string;
}

/**
 * Typed query-key factory. A key names one cached dataset and includes every
 * parameter that changes its result; an `all` key selects the whole resource.
 * Detail keys are prefixes of their derived views, so invalidating a detail also
 * invalidates what was loaded from it.
 */
export const queryKeys = {
	capabilities: { all: ['capabilities'] as const },
	energy: {
		all: ['energy'] as const,
		status: ['energy', 'status'] as const,
		ledger: (after: number, limit: number) => ['energy', 'ledger', after, limit] as const
	},
	jobs: {
		all: ['jobs'] as const,
		list: (filter: JobFilter) => ['jobs', 'list', filter] as const,
		detail: (jobId: string) => ['jobs', 'detail', jobId] as const
	},
	runs: {
		all: ['runs'] as const,
		list: (page: Page) => ['runs', 'list', page] as const,
		detail: (runId: string) => ['runs', 'detail', runId] as const,
		goodput: (runId: string) => ['runs', 'detail', runId, 'goodput'] as const
	},
	datasets: {
		all: ['datasets'] as const,
		list: (page: Page) => ['datasets', 'list', page] as const,
		detail: (datasetId: string) => ['datasets', 'detail', datasetId] as const,
		samples: (datasetId: string, split: typeof SplitNameSchema.Type, limit: number) =>
			['datasets', 'detail', datasetId, 'samples', split, limit] as const,
		difficulty: (datasetId: string, tokenizerId: string, buckets: number) =>
			['datasets', 'detail', datasetId, 'difficulty', tokenizerId, buckets] as const
	},
	tokenizers: {
		all: ['tokenizers'] as const,
		list: (page: Page) => ['tokenizers', 'list', page] as const,
		detail: (tokenizerId: string) => ['tokenizers', 'detail', tokenizerId] as const,
		vocabulary: (tokenizerId: string, page: Page) =>
			['tokenizers', 'detail', tokenizerId, 'vocabulary', page] as const,
		merges: (tokenizerId: string, page: Page) =>
			['tokenizers', 'detail', tokenizerId, 'merges', page] as const
	},
	modelConfigs: {
		all: ['model-configs'] as const,
		list: (page: Page) => ['model-configs', 'list', page] as const,
		profile: (name: string) => ['model-configs', 'profile', name] as const
	},
	checkpoints: {
		all: ['checkpoints'] as const,
		list: (page: Page) => ['checkpoints', 'list', page] as const,
		detail: (checkpointId: string) => ['checkpoints', 'detail', checkpointId] as const
	},
	exports: {
		all: ['exports'] as const,
		list: (page: Page) => ['exports', 'list', page] as const,
		detail: (exportId: string) => ['exports', 'detail', exportId] as const
	},
	experiments: {
		all: ['experiments'] as const,
		list: (page: Page) => ['experiments', 'list', page] as const,
		detail: (experimentId: string) => ['experiments', 'detail', experimentId] as const
	},
	statisticalModels: {
		all: ['statistical-models'] as const,
		list: (page: Page) => ['statistical-models', 'list', page] as const
	}
} as const;
