<!--
	Compare recorded runs on common axes. Each run streams its own events; failed and
	cancelled runs stay in the comparison with their status in the series name. Energy
	views appear only when runs recorded per-step energy; nothing is interpolated.
-->
<script lang="ts">
	import type { RunView } from '#lib/api/contract.js';
	import { RunTelemetry } from '#lib/telemetry/run-telemetry.svelte.js';
	import LineChart, { type Series } from './LineChart.svelte';

	let { runs, group }: { runs: readonly RunView[]; group: string } = $props();

	const ids = $derived(runs.map((run) => run.id).join(','));
	let streams = $state.raw<Array<{ run: RunView; telemetry: RunTelemetry }>>([]);
	$effect(() => {
		ids;
		const entries = runs.map((run) => ({ run, telemetry: new RunTelemetry() }));
		streams = entries;
		const stops = entries.map((entry) => entry.telemetry.connect({ runId: entry.run.id, stream: 'metrics', replay: 'full' }));
		return () => stops.forEach((stop) => stop());
	});

	const name = (run: RunView) => `${run.id.slice(0, 8)} (${run.status})`;

	const validation = (x: 'tokens' | 'elapsed' | 'energy'): Series[] =>
		streams.map(({ run, telemetry }) => {
			// Cumulative wall energy at each step, to place validations on an energy axis.
			const energyAt = new Map<number, number | null>();
			let total: number | null = 0;
			for (const step of telemetry.steps) {
				total = total === null || step.payload.wall_joules == null ? null : total + step.payload.wall_joules;
				energyAt.set(step.payload.optimizer_step, total);
			}
			return {
				name: name(run),
				points: telemetry.validations.flatMap((event) => {
					const position =
						x === 'tokens'
							? (event.payload.training_progress?.valid_tokens ?? null)
							: x === 'elapsed'
								? event.envelope.elapsed_ms / 1000
								: (energyAt.get(event.payload.optimizer_step) ?? null);
					return position === null ? [] : [[position, event.payload.ce_nats] as const];
				})
			};
		});

	const train = $derived(
		streams.map(({ run, telemetry }) => ({
			name: name(run),
			points: telemetry.steps.map((event) => [event.payload.total_tokens, event.payload.train_ce_nats] as const)
		}))
	);
	const byTokens = $derived(validation('tokens'));
	const byTime = $derived(validation('elapsed'));
	const byEnergy = $derived(validation('energy'));
	const energyAvailable = $derived(byEnergy.some((series) => series.points.length > 0));
</script>

<div class="grid gap-4 xl:grid-cols-2">
	<LineChart title="Training loss vs tokens" series={train} xName="valid training tokens" yName="train CE (nats/token)" {group} source="train_step events of each run" />
	<LineChart title="Validation loss vs tokens" series={byTokens} xName="valid training tokens" yName="validation CE (nats/token)" source="validation events (training_progress.valid_tokens)" />
	<LineChart title="Validation loss vs wall time" series={byTime} xName="attempt elapsed time (s)" yName="validation CE (nats/token)" source="validation events (elapsed since attempt start)" />
	{#if energyAvailable}
		<LineChart title="Validation loss vs measured energy" series={byEnergy} xName="cumulative wall energy (J)" yName="validation CE (nats/token)" source="train_step.wall_joules summed up to each validation" />
	{:else}
		<p class="text-muted-foreground rounded-md border border-dashed p-4 text-sm">
			No compared run recorded per-step wall energy, so there is no energy axis. Ledger charges under a conservative bound are upper
			estimates and are not used as a matched-energy axis.
		</p>
	{/if}
</div>
