/**
 * Verified checkpoints joined with their run and registered model configuration, so
 * pages can offer only valid choices (for example loop counts for Loop models).
 */
import { Effect, Schema } from 'effect';
import type { CheckpointView, ConfigView, RunView } from './api/contract.js';
import * as api from './api/endpoints.js';
import { ModelFacts } from './api/manifests.js';

export interface CatalogEntry {
	readonly checkpoint: CheckpointView;
	readonly run: RunView | null;
	readonly config: ConfigView | null;
	readonly facts: ModelFacts | null;
}

export const checkpointCatalog = Effect.all(
	[api.checkpoints({ limit: 500 }), api.runs({ limit: 500 }), api.modelConfigs({ limit: 500 })],
	{ concurrency: 3 }
).pipe(
	Effect.map(([checkpoints, runs, configs]) => {
		const runById = new Map(runs.items.map((run) => [run.id, run]));
		const configByDigest = new Map(configs.items.map((config) => [config.digest, config]));
		return checkpoints.items
			.filter((checkpoint) => checkpoint.verified)
			.map((checkpoint): CatalogEntry => {
				const run = runById.get(checkpoint.run_id) ?? null;
				const config = run ? (configByDigest.get(run.config_digest) ?? null) : null;
				const facts = config ? Schema.decodeUnknownOption(ModelFacts)(config.config_json) : null;
				return { checkpoint, run, config, facts: facts && facts._tag === 'Some' ? facts.value : null };
			});
	})
);

export const describeEntry = (entry: CatalogEntry) =>
	`${entry.checkpoint.id.slice(0, 8)} · ${entry.checkpoint.kind} step ${entry.checkpoint.optimizer_step} · ${entry.facts?.family ?? 'unknown family'}${entry.run ? ` · run ${entry.run.id.slice(0, 8)} (${entry.run.stage})` : ''}`;

/** Trained depth of a Loop model as a closed range, or null for dense models. */
export const trainedDepth = (facts: ModelFacts | null): { min: number; max: number; bound: number } | null => {
	const loop = facts?.loop;
	if (!loop) return null;
	if (loop.train_loops != null) return { min: loop.train_loops, max: loop.train_loops, bound: loop.max_inference_loops };
	if (loop.variable_loops) return { min: loop.variable_loops.min, max: loop.variable_loops.max, bound: loop.max_inference_loops };
	return { min: 1, max: loop.max_inference_loops, bound: loop.max_inference_loops };
};
