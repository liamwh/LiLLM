/**
 * Chart series derived from recorded telemetry. Every value is a recorded reading;
 * missing readings become gaps (`null`), never zero.
 */
import type { Series } from '#lib/components/studio/LineChart.svelte';
import type { TrainStep, Validation } from '#lib/api/telemetry.js';
import type { At } from './run-telemetry.svelte';

export type Axis = 'step' | 'tokens' | 'elapsed';

export const axisName: Record<Axis, string> = {
	step: 'optimizer step',
	tokens: 'valid training tokens',
	elapsed: 'elapsed time (s)'
};

const stepX = (event: At<TrainStep>, axis: Axis) =>
	axis === 'step'
		? event.payload.optimizer_step
		: axis === 'tokens'
			? event.payload.total_tokens
			: event.envelope.elapsed_ms / 1000;

/** Multiple attempts of one run are separate series: a resume restarts elapsed time. */
const byAttempt = <T>(events: readonly At<T>[]) => {
	const groups = new Map<string, At<T>[]>();
	for (const event of events) {
		const list = groups.get(event.envelope.attempt_id) ?? [];
		list.push(event);
		groups.set(event.envelope.attempt_id, list);
	}
	return [...groups.entries()];
};

const attemptSuffix = (index: number, total: number) => (total > 1 ? ` (attempt ${index + 1})` : '');

export const trainLoss = (steps: readonly At<TrainStep>[], axis: Axis): Series[] => {
	const attempts = byAttempt(steps);
	return attempts.map(([, events], index) => ({
		name: `train CE${attemptSuffix(index, attempts.length)}`,
		points: events.map((event) => [stepX(event, axis), event.payload.train_ce_nats] as const)
	}));
};

/** Validation is plotted against the training progress recorded with it. */
export const validationSeries = (
	validations: readonly At<Validation>[],
	axis: Axis,
	value: (payload: Validation) => number | null | undefined
): Series[] => {
	const splits = new Map<string, Array<readonly [number, number | null]>>();
	for (const event of validations) {
		const x =
			axis === 'step'
				? event.payload.optimizer_step
				: axis === 'tokens'
					? (event.payload.training_progress?.valid_tokens ?? null)
					: event.envelope.elapsed_ms / 1000;
		if (x === null) continue;
		const list = splits.get(event.payload.split) ?? [];
		list.push([x, value(event.payload) ?? null]);
		splits.set(event.payload.split, list);
	}
	return [...splits.entries()].map(([split, points]) => ({ name: `${split}`, points }));
};

export const groupSeries = (
	steps: readonly At<TrainStep>[],
	pick: (payload: TrainStep) => ReadonlyArray<{ group: string; value: number }>,
	axis: Axis
): Series[] => {
	const groups = new Map<string, Array<readonly [number, number | null]>>();
	for (const event of steps) {
		for (const entry of pick(event.payload)) {
			const list = groups.get(entry.group) ?? [];
			list.push([stepX(event, axis), entry.value]);
			groups.set(entry.group, list);
		}
	}
	return [...groups.entries()].map(([name, points]) => ({ name, points }));
};

export const readings = (
	steps: readonly At<TrainStep>[],
	axis: Axis,
	fields: ReadonlyArray<{ name: string; read: (payload: TrainStep) => number | null | undefined }>
): Series[] =>
	fields.map((field) => ({
		name: field.name,
		points: steps.map((event) => [stepX(event, axis), field.read(event.payload) ?? null] as const)
	}));
