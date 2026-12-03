/**
 * Typed operations over `/api/v1`. Each returns an Effect that decodes its response.
 * Request bodies follow the generated OpenAPI request types.
 */
import { Effect, Schema } from 'effect';
import type { components } from './openapi';
import { ApiClient } from './client';
import * as C from './contract';

type Body = components['schemas'];
type Page = { limit?: number; offset?: number };

const get = <S extends Schema.Top & { readonly DecodingServices: never }>(
	path: string,
	schema: S,
	query?: Record<string, string | number | boolean | null | undefined>
) =>
	Effect.gen(function* () {
		const api = yield* ApiClient;
		return yield* api.get(path, schema, query);
	});

const post = <S extends Schema.Top & { readonly DecodingServices: never }>(
	path: string,
	schema: S,
	body: unknown,
	idempotencyKey?: string
) =>
	Effect.gen(function* () {
		const api = yield* ApiClient;
		return yield* api.post(path, schema, { body, idempotencyKey });
	});

const id = (value: string) => encodeURIComponent(value);

export const capabilities = get('/capabilities', C.Capabilities);

export const jobs = (query: Page & { status?: C.JobState; kind?: C.Operation; run_id?: string } = {}) =>
	get('/jobs', C.JobListing, query);
export const job = (jobId: string) => get(`/jobs/${id(jobId)}`, C.JobView);

/** Flat `JobEnvelope`; the key makes resubmission of the same form idempotent. */
export type JobEnvelope = Body['JobInput'];
export const submitJob = (envelope: JobEnvelope, idempotencyKey: string) =>
	post('/jobs', C.Accepted, envelope, idempotencyKey);
export const submitGenerate = (envelope: JobEnvelope, idempotencyKey: string) =>
	post('/generate', C.Accepted, envelope, idempotencyKey);
export const submitInspect = (envelope: JobEnvelope, idempotencyKey: string) =>
	post('/inspect', C.Accepted, envelope, idempotencyKey);
export const cancelJob = (jobId: string, reason: string) =>
	post(`/jobs/${id(jobId)}/cancel`, C.JobView, { reason } satisfies Body['Cancel']);
export const cancelRun = (runId: string, reason: string) =>
	post(`/runs/${id(runId)}/cancel`, C.JobView, { reason } satisfies Body['Cancel']);

export const runs = (page: Page = {}) => get('/runs', C.RunListing, page);
export const run = (runId: string) => get(`/runs/${id(runId)}`, C.RunView);
export const goodput = (runId: string) => get(`/runs/${id(runId)}/goodput`, C.GoodputReport);

export const datasets = (page: Page = {}) => get('/datasets', C.DatasetListing, page);
export const dataset = (datasetId: string) => get(`/datasets/${id(datasetId)}`, C.DatasetView);
export const datasetSamples = (datasetId: string, split: typeof C.SplitName.Type, limit: number) =>
	get(`/datasets/${id(datasetId)}/samples`, C.Samples, { split, limit });
export const difficulty = (datasetId: string, tokenizerId: string, buckets: number) =>
	get(`/datasets/${id(datasetId)}/difficulty`, C.DifficultyInspection, { tokenizer_id: tokenizerId, buckets });

export const tokenizers = (page: Page = {}) => get('/tokenizers', C.TokenizerListing, page);
export const tokenizer = (tokenizerId: string) => get(`/tokenizers/${id(tokenizerId)}`, C.TokenizerView);
export const encode = (tokenizerId: string, text: string) =>
	post(`/tokenizers/${id(tokenizerId)}/encode`, C.Encoded, { text } satisfies Body['Encode']);
export const decode = (tokenizerId: string, tokenIds: readonly number[], allowSpecial: boolean) =>
	post(`/tokenizers/${id(tokenizerId)}/decode`, C.Decoded, {
		token_ids: [...tokenIds],
		allow_special: allowSpecial
	} satisfies Body['Decode']);
export const vocabulary = (tokenizerId: string, page: Page) =>
	get(`/tokenizers/${id(tokenizerId)}/vocabulary`, C.TokenListing, page);
export const merges = (tokenizerId: string, page: Page) =>
	get(`/tokenizers/${id(tokenizerId)}/merges`, C.MergeListing, page);

export const modelConfigs = (page: Page = {}) => get('/models/configs', C.ConfigListing, page);
export const inspectModel = (configToml: string) =>
	post('/models/configs/inspect', C.ModelInspection, { config_toml: configToml } satisfies Body['ModelInput']);
export const inspectProfile = (name: string) => get(`/models/configs/profiles/${id(name)}`, C.ModelInspection);

export const checkpoints = (page: Page = {}) => get('/checkpoints', C.CheckpointListing, page);
export const checkpoint = (checkpointId: string) => get(`/checkpoints/${id(checkpointId)}`, C.CheckpointView);
export const exportsList = (page: Page = {}) => get('/exports', C.ExportListing, page);
export const exportDetail = (exportId: string) => get(`/exports/${id(exportId)}`, C.ExportView);
export const exportPreflight = (options: Body['ExportOptions']) =>
	post('/exports/preflight', C.ExportCheck, options);
export const exportDownloadUrl = (exportId: string) => `/api/v1/exports/${id(exportId)}/download`;

export const experiments = (page: Page = {}) => get('/experiments', C.ExperimentListing, page);
export const experiment = (experimentId: string) => get(`/experiments/${id(experimentId)}`, C.ExperimentView);
export const dryRunExperiment = (input: unknown) => post('/experiments/dry-run', C.PlanCheck, input);
export const createExperiment = (input: unknown) => post('/experiments', C.ExperimentView, input);

export const statisticalModels = (page: Page = {}) => get('/statistical-models', C.StatisticalModelListing, page);

export const energy = get('/energy', C.EnergyStatus);
export const ledger = (after: number, limit: number) => get('/energy/ledger', C.LedgerPage, { after, limit });
export const approve = (body: Body['Approve']) => post('/energy/approval', C.Created, body);
export const releaseReserve = (body: Body['Release']) => post('/energy/reserve/release', C.Released, body);
export const ledgerCsvUrl = '/api/v1/energy/ledger.csv';

/** Reports whose rich structure the Studio shows verbatim; decoded as JSON values. */
export const matchedQuality = (baseline: string, candidate: string) =>
	get('/experiments/matched-quality', Schema.Unknown, { baseline, candidate });
export const fixedTpp = (runId: string) => get(`/experiments/fixed-tpp/${id(runId)}`, Schema.Unknown);
export const snapshot = (query: { run_id?: string; job_id?: string; stream: C.StreamName; after?: number; limit?: number }) =>
	get('/events/snapshot', C.Snapshot, query);
