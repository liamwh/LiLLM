<script lang="ts">
	import { resolve } from '$app/paths';
	import { Effect, Schema } from 'effect';
	import { mode } from 'mode-watcher';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { themeColor } from '#lib/charts/echarts.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import BarChart from '#lib/components/studio/BarChart.svelte';
	import EChart from '#lib/components/studio/EChart.svelte';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import GateNote from '#lib/components/studio/GateNote.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import LineChart from '#lib/components/studio/LineChart.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { checkpointCatalog, describeEntry, trainedDepth } from '#lib/catalog.js';
	import { real } from '#lib/format.js';
	import { cpuGate, isTerminal, newIdempotencyKey, useStudio } from '#lib/studio.svelte.js';
	import { RunTelemetry, describeStatus } from '#lib/telemetry/run-telemetry.svelte.js';

	const studio = useStudio();
	const catalog = remote(() => checkpointCatalog, { intervalMs: 30000 });
	const gate = $derived(cpuGate(studio.capabilities.value, 'inspect'));

	type Kind = 'attention' | 'activations' | 'embeddings' | 'weights' | 'loop_deltas';
	let kind = $state<Kind>('attention');
	let checkpointId = $state('');
	let prompt = $state('Once upon a time');
	let block = $state(0);
	let iteration = $state(1);
	let head = $state(0);
	let loopCount = $state('');
	let tokenIds = $state('');
	let parameter = $state('token_embd');

	const entry = $derived(catalog.value?.find((item) => item.checkpoint.id === checkpointId) ?? null);
	const depth = $derived(trainedDepth(entry?.facts ?? null));
	const layers = $derived(entry?.facts?.shape.n_layers ?? 0);
	const heads = $derived(entry?.facts?.shape.n_q_heads ?? 0);

	const request = () => {
		const loops = loopCount.trim() === '' ? null : Number(loopCount);
		if (depth && (loops === null || !Number.isInteger(loops) || loops < 1 || loops > depth.bound))
			return new InputError({ field: 'Loop count', message: `Loop models need a loop count from 1 to ${depth.bound}.` });
		const layer = [{ physical_block: block, iteration: depth ? iteration : 1 }];
		switch (kind) {
			case 'attention':
				return { kind, prompt, loop_count: loops, layers: layer, head };
			case 'activations':
				return { kind, prompt, loop_count: loops, layers: layer };
			case 'embeddings': {
				const ids = tokenIds.split(/[\s,]+/).filter(Boolean).map(Number);
				if (ids.length === 0 || ids.length > 256 || ids.some((id) => !Number.isInteger(id) || id < 0 || id > 65535))
					return new InputError({ field: 'Token IDs', message: 'Give 1–256 token IDs.' });
				return { kind, token_ids: ids };
			}
			case 'weights':
				return { kind, parameter };
			case 'loop_deltas':
				if (!depth || loops === null) return new InputError({ field: 'Loop count', message: 'Loop deltas need a Loop model and a loop count.' });
				return { kind, prompt, loop_count: loops };
		}
	};

	const inspect = action((_: void) => {
		if (!checkpointId) return Effect.fail(new InputError({ field: 'Checkpoint', message: 'Choose a verified checkpoint.' }));
		const body = request();
		if (body instanceof InputError) return Effect.fail(body);
		return api.submitInspect(
			{ kind: 'inspect', checkpoint_id: checkpointId, request_json: body, requires_cuda: false },
			newIdempotencyKey('inspect')
		);
	});
	const jobId = $derived(inspect.result?.id ?? null);
	const job = remote(() => (jobId ? api.job(jobId) : null), { intervalMs: 1500 });
	let telemetry = $state.raw<RunTelemetry | null>(null);
	$effect(() => {
		if (!jobId) return;
		const live = new RunTelemetry();
		telemetry = live;
		return live.connect({ jobId, stream: 'metrics', replay: 'full' });
	});

	const Label = Schema.Struct({ token_id: Schema.Number, text: Schema.String });
	const Histogram = Schema.Struct({ min: Schema.Finite, max: Schema.Finite, counts: Schema.Array(Schema.Number) });
	const Attention = Schema.Struct({ head: Schema.Number, tokens: Schema.Array(Label), probabilities: Schema.Array(Schema.Array(Schema.Finite)) });
	const Activations = Schema.Struct({ tokens: Schema.Array(Label), rms_per_token: Schema.Array(Schema.Finite), histogram: Histogram });
	const Embeddings = Schema.Struct({
		projection: Schema.String,
		tokens: Schema.Array(Label),
		points: Schema.Array(Schema.Struct({ token_id: Schema.Number, x: Schema.Finite, y: Schema.Finite }))
	});
	const Weights = Schema.Struct({ parameter: Schema.String, shape: Schema.Array(Schema.Number), sampled_values: Schema.Number, sampling: Schema.String, histogram: Histogram });
	const Deltas = Schema.Struct({ loop_count: Schema.Number, deltas: Schema.Array(Schema.Struct({ iteration: Schema.Number, relative_l2: Schema.Finite, cosine: Schema.Finite })) });
	type InspectResult = { layer: string | null } & (
		| { type: 'attention'; value: typeof Attention.Type | null }
		| { type: 'activations'; value: typeof Activations.Type | null }
		| { type: 'embeddings'; value: typeof Embeddings.Type | null }
		| { type: 'weights'; value: typeof Weights.Type | null }
		| { type: 'loop_deltas'; value: typeof Deltas.Type | null }
	);

	const results = $derived(
		(telemetry?.raw ?? []).flatMap((event): InspectResult[] => {
			if (event.type !== 'inspect') return [];
			const data = event.payload.summary.data;
			const decode = <S extends Schema.Top & { readonly DecodingServices: never }>(schema: S) => {
				const decoded = Schema.decodeUnknownOption(schema)(data);
				return decoded._tag === 'Some' ? decoded.value : null;
			};
			const layer = event.payload.logical_layer ?? null;
			switch (event.payload.kind) {
				case 'attention':
					return [{ type: 'attention' as const, layer, value: decode(Attention) }];
				case 'activations':
					return [{ type: 'activations' as const, layer, value: decode(Activations) }];
				case 'embeddings':
					return [{ type: 'embeddings' as const, layer, value: decode(Embeddings) }];
				case 'weights':
					return [{ type: 'weights' as const, layer, value: decode(Weights) }];
				case 'loop_deltas':
					return [{ type: 'loop_deltas' as const, layer, value: decode(Deltas) }];
				default:
					return [];
			}
		})
	);

	const binLabels = (histogram: typeof Histogram.Type) => {
		const width = (histogram.max - histogram.min) / Math.max(1, histogram.counts.length);
		return histogram.counts.map((_, index) => `${real(histogram.min + index * width, 3)}…${real(histogram.min + (index + 1) * width, 3)}`);
	};

	const palette = $derived.by(() => {
		mode.current;
		return { text: themeColor('muted-foreground'), low: themeColor('background'), high: themeColor('chart-1'), masked: themeColor('muted') };
	});
	const heatmap = (value: typeof Attention.Type) => {
		const labels = value.tokens.map((token) => token.text);
		const data: Array<[number, number, number]> = [];
		const masked: Array<[number, number, number]> = [];
		value.probabilities.forEach((row, query) =>
			row.forEach((probability, key) => (key > query ? masked : data).push([key, query, probability]))
		);
		return {
			tooltip: { formatter: (params: { value: [number, number, number] }) => `query ${labels[params.value[1]]} → key ${labels[params.value[0]]}: ${real(params.value[2], 3)}` },
			grid: { left: 90, right: 20, top: 10, bottom: 90 },
			xAxis: { type: 'category', data: labels, name: 'key token', nameLocation: 'middle', nameGap: 70, axisLabel: { rotate: 60, color: palette.text } },
			yAxis: { type: 'category', data: labels, name: 'query token', inverse: true, axisLabel: { color: palette.text } },
			visualMap: { min: 0, max: 1, calculable: true, orient: 'horizontal', left: 'center', bottom: 0, seriesIndex: 0, inRange: { color: [palette.low, palette.high] }, textStyle: { color: palette.text } },
			series: [
				{ name: 'attention probability', type: 'heatmap', data },
				{ name: 'causally masked', type: 'heatmap', data: masked, itemStyle: { color: palette.masked, borderColor: palette.low, borderWidth: 1 } }
			]
		};
	};
	const scatter = (value: typeof Embeddings.Type) => ({
		tooltip: { formatter: (params: { data: [number, number, string] }) => `${params.data[2]} (${real(params.data[0], 3)}, ${real(params.data[1], 3)})` },
		grid: { left: 50, right: 20, top: 10, bottom: 40 },
		xAxis: { type: 'value', name: 'projection x', nameLocation: 'middle', nameGap: 26, axisLabel: { color: palette.text } },
		yAxis: { type: 'value', name: 'projection y', axisLabel: { color: palette.text } },
		series: [
			{
				type: 'scatter',
				symbolSize: 8,
				label: { show: value.points.length <= 40, formatter: (params: { data: [number, number, string] }) => params.data[2], position: 'right', color: palette.text },
				data: value.points.map((point) => [point.x, point.y, value.tokens.find((token) => token.token_id === point.token_id)?.text ?? String(point.token_id)])
			}
		]
	});
</script>

<PageHeader
	title="Interpretability"
	description="Bounded inspection jobs on checkpoint snapshots: attention, activations, embeddings, weights and recurrent state change. Each request runs once on the worker (≤ 64 prompt tokens, ≤ 8 layers); nothing is computed on live training steps."
/>

<div class="grid gap-4 xl:grid-cols-[24rem_1fr]">
	<Panel title="Inspection request">
		<RemoteView remote={catalog} what="checkpoints">
			{#snippet children(entries)}
				{#if entries.length === 0}
					<Empty title="No verified checkpoint" />
				{:else}
					<form
						class="flex flex-col gap-3 text-sm"
						onsubmit={(event) => {
							event.preventDefault();
							inspect.run();
						}}
					>
						<label class="space-y-1"><span class="font-medium">Checkpoint</span>
							<select bind:value={checkpointId} class="bg-background w-full rounded-md border px-2 py-1 text-xs">
								<option value="" disabled>Choose</option>
								{#each entries as item (item.checkpoint.id)}<option value={item.checkpoint.id}>{describeEntry(item)}</option>{/each}
							</select></label
						>
						<label class="space-y-1"><span class="font-medium">Inspection</span>
							<select bind:value={kind} class="bg-background w-full rounded-md border px-2 py-1">
								<option value="attention">Attention heatmap</option>
								<option value="activations">Activations</option>
								<option value="embeddings">Embedding projection</option>
								<option value="weights">Weight histogram</option>
								<option value="loop_deltas" disabled={!depth}>Recurrent state change (Loop only)</option>
							</select></label
						>
						{#if kind !== 'embeddings' && kind !== 'weights'}
							<label class="space-y-1"><span class="font-medium">Prompt (≤ 64 tokens)</span>
								<input bind:value={prompt} class="bg-background w-full rounded-md border px-2 py-1 font-mono" /></label
							>
						{/if}
						{#if kind === 'attention' || kind === 'activations'}
							<div class="grid grid-cols-3 gap-2">
								<label class="space-y-1"><span class="text-xs font-medium">Physical block</span>
									<input type="number" min="0" max={Math.max(0, layers - 1)} bind:value={block} class="bg-background w-full rounded-md border px-2 py-1" /></label
								>
								<label class="space-y-1"><span class="text-xs font-medium">Iteration</span>
									<input type="number" min="1" disabled={!depth} bind:value={iteration} class="bg-background w-full rounded-md border px-2 py-1" /></label
								>
								{#if kind === 'attention'}
									<label class="space-y-1"><span class="text-xs font-medium">Head</span>
										<input type="number" min="0" max={Math.max(0, heads - 1)} bind:value={head} class="bg-background w-full rounded-md border px-2 py-1" /></label
									>
								{/if}
							</div>
						{/if}
						{#if depth && kind !== 'embeddings' && kind !== 'weights'}
							<label class="space-y-1"><span class="font-medium">Loop count (1–{depth.bound})</span>
								<input bind:value={loopCount} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" /></label
							>
						{/if}
						{#if kind === 'embeddings'}
							<label class="space-y-1"><span class="font-medium">Token IDs</span>
								<input bind:value={tokenIds} placeholder="e.g. 97 98 99 256 257" class="bg-background w-full rounded-md border px-2 py-1 font-mono" /></label
							>
						{/if}
						{#if kind === 'weights'}
							<label class="space-y-1"><span class="font-medium">Parameter</span>
								<input bind:value={parameter} class="bg-background w-full rounded-md border px-2 py-1 font-mono" />
								<span class="text-muted-foreground block text-xs">Tensor names are listed on Architecture (e.g. blocks.0.attn_q).</span></label
							>
						{/if}
						<Button type="submit" disabled={!gate.allowed || inspect.pending || !checkpointId}>Run inspection</Button>
						<GateNote {gate} />
						{#if inspect.error}<Failure error={inspect.error} title="Inspection was not admitted" />{/if}
					</form>
				{/if}
			{/snippet}
		</RemoteView>
	</Panel>

	<div class="flex min-w-0 flex-col gap-4">
		{#if !inspect.result}
			<Panel title="Result"><Empty title="No inspection yet">Results are the worker's bounded summaries of one forward pass.</Empty></Panel>
		{:else}
			<div class="flex flex-wrap items-center gap-3 text-sm">
				<span>Job <Id id={inspect.result.id} href={resolve('/jobs/[id]', { id: inspect.result.id })} /></span>
				{#if job.value}<StatusBadge status={job.value.status} />{/if}
				{#if telemetry}<span role="status" aria-live="polite" class="text-muted-foreground text-xs">{describeStatus(telemetry.status)}</span>{/if}
			</div>
			{#if job.value && isTerminal(job.value.status) && results.length === 0}
				<Empty title="No inspection summary was published">{job.value.status === 'failed' ? 'The job failed; see the job page.' : ''}</Empty>
			{/if}
			{#each results as result, index (index)}
				{#if result.value === null}
					<p class="text-destructive text-sm">A {result.type} summary did not match the expected shape; see the job's event log.</p>
				{:else if result.type === 'attention'}
					<Panel title={`Attention, head ${result.value.head}${result.layer ? `, layer ${result.layer}` : ''}`} description="Rows are queries, columns keys; masked future positions are grey">
						<EChart option={heatmap(result.value)} class="h-[28rem]" label="Attention probabilities by query and key token" />
					</Panel>
				{:else if result.type === 'activations'}
					<Panel title={`Activations${result.layer ? `, layer ${result.layer}` : ''}`}>
						<BarChart title="RMS per token" categories={result.value.tokens.map((token, i) => `${i}:${token.text}`)} series={[{ name: 'RMS', values: result.value.rms_per_token }]} xName="token" yName="activation RMS" source="inspect activations" />
						<BarChart title="Activation histogram" categories={binLabels(result.value.histogram)} series={[{ name: 'count', values: result.value.histogram.counts }]} xName="activation value (bin)" yName="count" source="inspect activations" />
					</Panel>
				{:else if result.type === 'embeddings'}
					<Panel title="Embedding projection" description={`Deterministic projection ${result.value.projection}; axes have no unit`}>
						<EChart option={scatter(result.value)} class="h-96" label="Two-dimensional token embedding projection" />
					</Panel>
				{:else if result.type === 'weights'}
					<Panel title={`Weights: ${result.value.parameter}`} description={`shape [${result.value.shape.join(', ')}], ${result.value.sampled_values} values sampled (${result.value.sampling})`}>
						<BarChart title="Weight histogram" categories={binLabels(result.value.histogram)} series={[{ name: 'count', values: result.value.histogram.counts }]} xName="weight value (bin)" yName="count" source="inspect weights" />
					</Panel>
				{:else if result.type === 'loop_deltas'}
					<Panel title={`Recurrent state change at R = ${result.value.loop_count}`}>
						<LineChart
							title="Hidden-state convergence"
							series={[
								{ name: 'relative L2 change', points: result.value.deltas.map((delta) => [delta.iteration, delta.relative_l2] as const) },
								{ name: 'cosine to previous', points: result.value.deltas.map((delta) => [delta.iteration, delta.cosine] as const) }
							]}
							xName="loop iteration"
							yName="ratio (dimensionless)"
							source="inspect loop_deltas"
						/>
					</Panel>
				{/if}
			{/each}
		{/if}
	</div>
</div>
