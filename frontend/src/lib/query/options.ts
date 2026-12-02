/**
 * TanStack Query bindings for the typed Effect API.
 *
 * The flow is UI → TanStack Query → Effect service → `/api/v1`. Each factory
 * returns options for `createQuery`; pass them through an accessor so that a
 * reactive parameter selects a new query:
 *
 * ```svelte
 * const filter = $state<JobFilter>({});
 * const jobs = createQuery(() => jobsQuery(filter));
 * ```
 *
 * A query rejects with the typed `ApiFailure` from `#lib/api/errors`, so
 * components branch on `error._tag` and never on message strings. Abandoning a
 * query aborts its request: TanStack's signal interrupts the Effect fibre.
 */
import { queryOptions, type QueryKey } from '@tanstack/svelte-query';
import { Cause, Effect, Exit, Fiber } from 'effect';
import * as api from '#lib/api/endpoints.js';
import type { ApiFailure } from '#lib/api/errors.js';
import { runtime, type Outcome, type Services } from '#lib/api/runtime.js';
import { queryKeys, type JobFilter, type Page } from './keys';

type Read<A> = Effect.Effect<A, ApiFailure, Services>;

/** Run a read on the shared runtime; an abort signal interrupts the fibre and its request. */
const read =
	<A>(program: () => Read<A>) =>
	async ({ signal }: { signal: AbortSignal }): Promise<A> => {
		const fiber = runtime.runFork(
			program().pipe(
				Effect.match({
					onFailure: (error): Outcome<A, ApiFailure> => ({ ok: false, error }),
					onSuccess: (value): Outcome<A, ApiFailure> => ({ ok: true, value })
				})
			)
		);
		signal.addEventListener('abort', () => runtime.runFork(Fiber.interrupt(fiber)), {
			once: true
		});
		const exit = await runtime.runPromise(Fiber.await(fiber));
		if (Exit.isFailure(exit)) throw Cause.squash(exit.cause);
		const outcome = exit.value;
		if (!outcome.ok) throw outcome.error;
		return outcome.value;
	};

const studioQuery = <A>(queryKey: QueryKey, program: () => Read<A>) =>
	queryOptions({ queryKey, queryFn: read(program) });

export const capabilitiesQuery = () =>
	studioQuery(queryKeys.capabilities.all, () => api.capabilities);

export const energyQuery = () => studioQuery(queryKeys.energy.status, () => api.energy);
export const ledgerQuery = (after: number, limit: number) =>
	studioQuery(queryKeys.energy.ledger(after, limit), () => api.ledger(after, limit));

export const jobsQuery = (filter: JobFilter = {}) =>
	studioQuery(queryKeys.jobs.list(filter), () => api.jobs(filter));
export const jobQuery = (jobId: string) =>
	studioQuery(queryKeys.jobs.detail(jobId), () => api.job(jobId));

export const runsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.runs.list(page), () => api.runs(page));
export const runQuery = (runId: string) =>
	studioQuery(queryKeys.runs.detail(runId), () => api.run(runId));
export const goodputQuery = (runId: string) =>
	studioQuery(queryKeys.runs.goodput(runId), () => api.goodput(runId));

export const datasetsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.datasets.list(page), () => api.datasets(page));
export const datasetQuery = (datasetId: string) =>
	studioQuery(queryKeys.datasets.detail(datasetId), () => api.dataset(datasetId));
export const datasetSamplesQuery = (datasetId: string, split: Parameters<typeof api.datasetSamples>[1], limit: number) =>
	studioQuery(queryKeys.datasets.samples(datasetId, split, limit), () => api.datasetSamples(datasetId, split, limit));
export const datasetDifficultyQuery = (datasetId: string, tokenizerId: string, buckets: number) =>
	studioQuery(
		queryKeys.datasets.difficulty(datasetId, tokenizerId, buckets),
		() => api.difficulty(datasetId, tokenizerId, buckets)
	);

export const tokenizersQuery = (page: Page = {}) =>
	studioQuery(queryKeys.tokenizers.list(page), () => api.tokenizers(page));
export const tokenizerQuery = (tokenizerId: string) =>
	studioQuery(queryKeys.tokenizers.detail(tokenizerId), () => api.tokenizer(tokenizerId));
export const vocabularyQuery = (tokenizerId: string, page: Page) =>
	studioQuery(
		queryKeys.tokenizers.vocabulary(tokenizerId, page),
		() => api.vocabulary(tokenizerId, page)
	);
export const mergesQuery = (tokenizerId: string, page: Page) =>
	studioQuery(queryKeys.tokenizers.merges(tokenizerId, page), () => api.merges(tokenizerId, page));

export const modelConfigsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.modelConfigs.list(page), () => api.modelConfigs(page));
export const modelProfileQuery = (name: string) =>
	studioQuery(queryKeys.modelConfigs.profile(name), () => api.inspectProfile(name));

export const checkpointsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.checkpoints.list(page), () => api.checkpoints(page));
export const checkpointQuery = (checkpointId: string) =>
	studioQuery(queryKeys.checkpoints.detail(checkpointId), () => api.checkpoint(checkpointId));

export const exportsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.exports.list(page), () => api.exportsList(page));
export const exportQuery = (exportId: string) =>
	studioQuery(queryKeys.exports.detail(exportId), () => api.exportDetail(exportId));

export const experimentsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.experiments.list(page), () => api.experiments(page));
export const experimentQuery = (experimentId: string) =>
	studioQuery(queryKeys.experiments.detail(experimentId), () => api.experiment(experimentId));

export const statisticalModelsQuery = (page: Page = {}) =>
	studioQuery(queryKeys.statisticalModels.list(page), () => api.statisticalModels(page));
