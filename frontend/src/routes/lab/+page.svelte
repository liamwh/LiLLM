<script lang="ts">
	import { resolve } from '$app/paths';
	import { Duration, Effect } from 'effect';
	import type { JobView } from '#lib/api/contract.js';
	import * as api from '#lib/api/endpoints.js';
	import { InputError, type StudioFailure } from '#lib/api/errors.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { decodePayload } from '#lib/api/telemetry.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import BarChart from '#lib/components/studio/BarChart.svelte';
	import CompareRuns from '#lib/components/studio/CompareRuns.svelte';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import GateNote from '#lib/components/studio/GateNote.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { checkpointCatalog, describeEntry, trainedDepth } from '#lib/catalog.js';
	import { count, label, real } from '#lib/format.js';
	import { generationJson, outputs } from '#lib/generation.js';
	import { cpuGate, isTerminal, newIdempotencyKey, useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const runs = remote(() => api.runs({ limit: 500 }), { intervalMs: 10000 });
	const configs = remote(() => api.modelConfigs({ limit: 500 }), { intervalMs: 30000 });
	const catalog = remote(() => checkpointCatalog, { intervalMs: 30000 });
	const configByDigest = $derived(new Map((configs.value?.items ?? []).map((config) => [config.digest, config])));

	// Run comparison
	let chosen = $state<string[]>([]);
	const chosenRuns = $derived((runs.value?.items ?? []).filter((run) => chosen.includes(run.id)));

	// Matched-quality report
	let baseline = $state('');
	let candidate = $state('');
	let pair = $state.raw<{ baseline: string; candidate: string } | null>(null);
	const matched = remote(() => (pair ? api.matchedQuality(pair.baseline, pair.candidate) : null));

	// Recurrence depth sweep: one new generation request (and cache) per depth.
	const loopEntries = $derived((catalog.value ?? []).filter((entry) => entry.facts?.loop));
	let sweepCheckpoint = $state('');
	let sweepPrompt = $state('Once upon a time');
	let sweepDepths = $state('1, 2, 3');
	let sweepTokens = $state(16);
	const sweepEntry = $derived(loopEntries.find((entry) => entry.checkpoint.id === sweepCheckpoint) ?? null);
	const sweepRange = $derived(trainedDepth(sweepEntry?.facts ?? null));
	const gate = $derived(cpuGate(studio.capabilities.value, 'generate'));

	interface DepthResult {
		readonly depth: number;
		readonly job: JobView | null;
		readonly text: string;
		readonly tokens: number;
		readonly elapsedMs: number | null;
		readonly firstTokenMs: number | null;
		readonly tokensPerSecond: number | null;
		readonly logprobMean: number | null;
		readonly stopReason: string | null;
		readonly outside: boolean;
		readonly error: StudioFailure | null;
	}
	let sweep = $state.raw<DepthResult[]>([]);

	const waitForJob = (id: string) =>
		Effect.gen(function* () {
			for (;;) {
				const job = yield* api.job(id);
				if (isTerminal(job.status)) return job;
				yield* Effect.sleep(Duration.millis(750));
			}
		});

	const runDepth = (depth: number) =>
		Effect.gen(function* () {
			const accepted = yield* api.submitGenerate(
				{
					kind: 'generate',
					session_id: crypto.randomUUID(),
					checkpoint_id: sweepCheckpoint,
					prompt: sweepPrompt,
					loops: depth,
					compare_with: [],
					generation_json: generationJson({
						maxNewTokens: sweepTokens,
						reportCandidates: 0,
						loopCount: depth,
						cachedPrefix: true,
						sampling: { mode: 'greedy', temperature: 1, topK: null, topP: null, seed: 0, repetitionPenalty: 1, repetitionWindow: 0 }
					}),
					requires_cuda: false
				},
				newIdempotencyKey(`sweep-${depth}`)
			);
			const job = yield* waitForJob(accepted.id);
			const frames = yield* api.snapshot({ job_id: job.id, stream: 'samples', after: 0, limit: 512 });
			const decoded = frames.items.map(decodePayload).flatMap((event) => (event.type === 'sample' ? [event] : []));
			const output = outputs(decoded)[0];
			return {
				depth,
				job,
				text: output?.text ?? '',
				tokens: output?.stop?.generated_token_ids.length ?? output?.tokens.length ?? 0,
				elapsedMs: output?.stop ? output.stop.elapsed_us / 1000 : null,
				firstTokenMs: output?.stop?.first_token_latency_us == null ? null : output.stop.first_token_latency_us / 1000,
				tokensPerSecond: output?.stop?.tokens_per_second ?? null,
				logprobMean: output?.stop?.logprob_mean ?? null,
				stopReason: output?.stop?.stop_reason ?? null,
				outside: output?.start?.outside_training_depth ?? false,
				error: null
			} satisfies DepthResult;
		});

	const startSweep = action((_: void) => {
		const depths = [...new Set(sweepDepths.split(/[\s,]+/).filter(Boolean).map(Number))];
		if (!sweepEntry || !sweepRange) return Effect.fail(new InputError({ field: 'Checkpoint', message: 'Choose a Loop-family checkpoint.' }));
		if (depths.length === 0 || depths.length > 8 || depths.some((depth) => !Number.isInteger(depth) || depth < 1 || depth > sweepRange.bound))
			return Effect.fail(new InputError({ field: 'Depths', message: `Give 1–8 whole loop counts from 1 to ${sweepRange.bound}.` }));
		sweep = [];
		return Effect.forEach(depths, (depth) =>
			runDepth(depth).pipe(
				Effect.match({
					onFailure: (error): DepthResult => ({ depth, job: null, text: '', tokens: 0, elapsedMs: null, firstTokenMs: null, tokensPerSecond: null, logprobMean: null, stopReason: null, outside: false, error }),
					onSuccess: (result) => result
				}),
				Effect.tap((result) => Effect.sync(() => (sweep = [...sweep, result])))
			)
		);
	});
	const measured = $derived(sweep.filter((result) => result.elapsedMs !== null));
</script>

<PageHeader
	title="Scaling & recurrence laboratory"
	description="Compare recorded runs on shared axes and measure inference across recurrent depths. Every value is from an actual run or request; fixture-scale runs show workflow, not statistically meaningful differences."
/>

<Panel title="Compare runs" description="Choose up to four runs; failed and cancelled runs are included as recorded">
	<RemoteView remote={runs} what="runs">
		{#snippet children(page)}
			{#if page.items.length === 0}
				<Empty title="No runs yet" />
			{:else}
				<div class="max-h-60 overflow-auto rounded-md border">
					<table class="w-full text-sm">
						<caption class="sr-only">Runs available for comparison</caption>
						<thead class="bg-muted/60 text-muted-foreground sticky top-0 text-left text-xs">
							<tr>
								<th scope="col" class="px-2 py-1 font-medium"><span class="sr-only">Compare</span></th>
								<th scope="col" class="px-2 py-1 font-medium">Run</th>
								<th scope="col" class="px-2 py-1 font-medium">Status</th>
								<th scope="col" class="px-2 py-1 font-medium">Model</th>
								<th scope="col" class="px-2 py-1 text-right font-medium">Unique parameters</th>
								<th scope="col" class="px-2 py-1 font-medium">Stage</th>
							</tr>
						</thead>
						<tbody>
							{#each page.items as run (run.id)}
								{@const config = configByDigest.get(run.config_digest)}
								<tr class="border-t">
									<td class="px-2 py-1"
										><input
											type="checkbox"
											aria-label={`Compare run ${run.id.slice(0, 8)}`}
											value={run.id}
											bind:group={chosen}
											disabled={!chosen.includes(run.id) && chosen.length >= 4}
										/></td
									>
									<td class="px-2 py-1"><Id id={run.id} href={resolve('/runs/[id]', { id: run.id })} /></td>
									<td class="px-2 py-1"><StatusBadge status={run.status} /></td>
									<td class="px-2 py-1 text-xs">{config ? `${config.family} · ${config.profile}` : 'unregistered config'}</td>
									<td class="px-2 py-1 text-right font-mono text-xs">{config ? count(config.parameter_count) : '—'}</td>
									<td class="px-2 py-1 text-xs">{run.stage}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
		{/snippet}
	</RemoteView>
	{#if chosenRuns.length > 0}
		<CompareRuns runs={chosenRuns} group="lab-compare" />
		<p class="text-muted-foreground text-xs">
			Runs with different datasets, tokenizers or evaluation coverage are not directly comparable; check provenance on each run before
			drawing conclusions. One seed per configuration gives no confidence interval.
		</p>
	{/if}
</Panel>

<Panel title="Matched-quality comparison" description="Server report for a baseline and candidate run at matched validation quality">
	<form
		class="flex flex-wrap items-end gap-3 text-sm"
		onsubmit={(event) => {
			event.preventDefault();
			if (baseline && candidate && baseline !== candidate) pair = { baseline, candidate };
		}}
	>
		{#each [['Baseline run', 'baseline'], ['Candidate run', 'candidate']] as const as [title, which] (which)}
			<label class="space-y-1"><span class="block font-medium">{title}</span>
				{#if which === 'baseline'}
					<select bind:value={baseline} class="bg-background rounded-md border px-2 py-1 text-xs">
						<option value="">choose</option>
						{#each runs.value?.items ?? [] as run (run.id)}<option value={run.id}>{run.id.slice(0, 8)} ({run.status})</option>{/each}
					</select>
				{:else}
					<select bind:value={candidate} class="bg-background rounded-md border px-2 py-1 text-xs">
						<option value="">choose</option>
						{#each runs.value?.items ?? [] as run (run.id)}<option value={run.id}>{run.id.slice(0, 8)} ({run.status})</option>{/each}
					</select>
				{/if}
			</label>
		{/each}
		<Button type="submit" variant="outline" disabled={!baseline || !candidate || baseline === candidate}>Compare</Button>
	</form>
	{#if pair}
		{#if matched.error}<Failure error={matched.error} title="No matched-quality comparison for this pair" />{/if}
		{#if matched.value !== undefined}
			<p class="text-warning text-xs">Energy figures in this report are bound estimates unless the report says a wall meter measured them.</p>
			<pre class="bg-muted/40 max-h-96 overflow-auto rounded p-2 text-xs">{JSON.stringify(matched.value, null, 2)}</pre>
		{/if}
	{/if}
</Panel>

<Panel title="Recurrence depth sweep" description="Same prompt and greedy settings at several loop counts; each depth is a new request with a new cache">
	<RemoteView remote={catalog} what="checkpoints">
		{#snippet children()}
			{#if loopEntries.length === 0}
				<Empty title="No Loop-family checkpoint">
					Train a Loop model (for example from configs/micro-loop.toml) to measure depth. Depth sweeps are never simulated.
				</Empty>
			{:else}
				<form
					class="grid gap-3 text-sm md:grid-cols-2"
					onsubmit={(event) => {
						event.preventDefault();
						startSweep.run();
					}}
				>
					<label class="space-y-1 md:col-span-2"><span class="font-medium">Loop checkpoint</span>
						<select bind:value={sweepCheckpoint} class="bg-background w-full rounded-md border px-2 py-1 text-xs">
							<option value="" disabled>Choose</option>
							{#each loopEntries as entry (entry.checkpoint.id)}<option value={entry.checkpoint.id}>{describeEntry(entry)}</option>{/each}
						</select></label
					>
					<label class="space-y-1 md:col-span-2"><span class="font-medium">Prompt</span>
						<input bind:value={sweepPrompt} class="bg-background w-full rounded-md border px-2 py-1 font-mono" /></label
					>
					<label class="space-y-1"><span class="font-medium">Loop counts {sweepRange ? `(1–${sweepRange.bound})` : ''}</span>
						<input bind:value={sweepDepths} class="bg-background w-full rounded-md border px-2 py-1 font-mono" /></label
					>
					<label class="space-y-1"><span class="font-medium">New tokens per depth</span>
						<input type="number" min="1" max="128" bind:value={sweepTokens} class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					{#if sweepRange}
						<p class="text-muted-foreground text-xs md:col-span-2">
							Trained depth {sweepRange.min === sweepRange.max ? `R = ${sweepRange.min}` : `R ∈ [${sweepRange.min}, ${sweepRange.max}]`}. Depths outside it are
							extrapolation and are flagged. Each depth is a separate worker job charged to the ledger.
						</p>
					{/if}
					<Button type="submit" class="w-fit" disabled={!gate.allowed || startSweep.pending || !sweepCheckpoint}>{startSweep.pending ? 'Running sweep…' : 'Run sweep'}</Button>
					<GateNote {gate} />
				</form>
				{#if startSweep.error}<Failure error={startSweep.error} title="Sweep did not start" />{/if}
				{#if sweep.length > 0}
					<div class="overflow-x-auto rounded-md border">
						<table class="w-full text-sm">
							<caption class="sr-only">Depth sweep results</caption>
							<thead class="bg-muted/60 text-muted-foreground text-left text-xs">
								<tr>
									<th scope="col" class="px-2 py-1 font-medium">R</th>
									<th scope="col" class="px-2 py-1 font-medium">Job</th>
									<th scope="col" class="px-2 py-1 text-right font-medium">Tokens</th>
									<th scope="col" class="px-2 py-1 text-right font-medium">Elapsed (ms)</th>
									<th scope="col" class="px-2 py-1 text-right font-medium">First token (ms)</th>
									<th scope="col" class="px-2 py-1 text-right font-medium">Tokens/s</th>
									<th scope="col" class="px-2 py-1 text-right font-medium">Mean log p</th>
									<th scope="col" class="px-2 py-1 font-medium">Output</th>
								</tr>
							</thead>
							<tbody>
								{#each sweep as result (result.depth)}
									<tr class="border-t align-top">
										<td class="px-2 py-1 font-mono">{result.depth}{#if result.outside}<span class="text-warning"> (extrapolated)</span>{/if}</td>
										<td class="px-2 py-1">{#if result.job}<Id id={result.job.id} href={resolve('/jobs/[id]', { id: result.job.id })} /> <StatusBadge status={result.job.status} />{/if}</td>
										<td class="px-2 py-1 text-right font-mono">{result.tokens}</td>
										<td class="px-2 py-1 text-right font-mono">{result.elapsedMs == null ? '—' : real(result.elapsedMs, 4)}</td>
										<td class="px-2 py-1 text-right font-mono">{result.firstTokenMs == null ? '—' : real(result.firstTokenMs, 3)}</td>
										<td class="px-2 py-1 text-right font-mono">{result.tokensPerSecond == null ? '—' : real(result.tokensPerSecond, 3)}</td>
										<td class="px-2 py-1 text-right font-mono">{result.logprobMean == null ? '—' : real(result.logprobMean, 3)}</td>
										<td class="px-2 py-1 font-mono text-xs whitespace-pre-wrap">
											{#if result.error}<span class="text-destructive">{result.error.message}</span>{:else}{result.text || '(no tokens)'} · {label(result.stopReason ?? 'missing stop frame')}{/if}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
					{#if measured.length > 1}
						<BarChart
							title="Generation time by loop count"
							categories={measured.map((result) => `R = ${result.depth}`)}
							series={[{ name: 'elapsed (ms)', values: measured.map((result) => result.elapsedMs ?? 0) }]}
							xName="loop count"
							yName="elapsed time (ms)"
							source="stop frames of each generation job (measured on the worker)"
						/>
					{/if}
					<p class="text-muted-foreground text-xs">
						Per-depth validation BPB and state convergence come from evaluation runs and recurrence_diagnostics events on the run page;
						depths without such a run have no observation.
					</p>
				{/if}
			{/if}
		{/snippet}
	</RemoteView>
</Panel>
