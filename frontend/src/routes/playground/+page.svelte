<script lang="ts">
	import { resolve } from '$app/paths';
	import { Effect } from 'effect';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import GateNote from '#lib/components/studio/GateNote.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { checkpointCatalog, describeEntry, trainedDepth } from '#lib/catalog.js';
	import { bytes, label, real } from '#lib/format.js';
	import { generationJson, outputs } from '#lib/generation.js';
	import { cpuGate, isTerminal, newIdempotencyKey, useStudio } from '#lib/studio.svelte.js';
	import { RunTelemetry, describeStatus } from '#lib/telemetry/run-telemetry.svelte.js';

	const studio = useStudio();
	const catalog = remote(() => checkpointCatalog, { intervalMs: 15000 });

	let primary = $state('');
	let compare = $state<string[]>([]);
	let prompt = $state('Once upon a time');
	let mode = $state<'greedy' | 'stochastic'>('greedy');
	let temperature = $state(0.8);
	let topK = $state('');
	let topP = $state('');
	let seed = $state(42);
	let repetitionPenalty = $state(1);
	let repetitionWindow = $state(0);
	let maxNewTokens = $state(32);
	let reportCandidates = $state(5);
	let loopCount = $state('');
	let cachedPrefix = $state(true);

	const entry = $derived(catalog.value?.find((item) => item.checkpoint.id === primary) ?? null);
	const depth = $derived(trainedDepth(entry?.facts ?? null));
	const loops = $derived(loopCount.trim() === '' ? null : Number(loopCount));
	const extrapolating = $derived(depth !== null && loops !== null && (loops < depth.min || loops > depth.max));
	const caps = $derived(studio.capabilities.value);
	const gate = $derived(cpuGate(caps, 'generate'));

	const envelope = () => {
		if (!primary) return new InputError({ field: 'Checkpoint', message: 'Choose a verified checkpoint.' });
		if (!prompt) return new InputError({ field: 'Prompt', message: 'Enter a prompt.' });
		if (caps && new TextEncoder().encode(prompt).length > caps.max_generation_prompt_bytes)
			return new InputError({ field: 'Prompt', message: `Prompts are limited to ${caps.max_generation_prompt_bytes} bytes.` });
		if (depth && (loops === null || !Number.isInteger(loops) || loops < 1 || loops > depth.bound))
			return new InputError({ field: 'Loop count', message: `Choose a loop count from 1 to ${depth.bound} for this Loop model.` });
		if (!depth && loops !== null) return new InputError({ field: 'Loop count', message: 'Dense models take no loop count.' });
		const k = topK.trim() === '' ? null : Number(topK);
		const p = topP.trim() === '' ? null : Number(topP);
		if (mode === 'stochastic' && (!(temperature > 0) || (k !== null && !(Number.isInteger(k) && k > 0)) || (p !== null && !(p > 0 && p <= 1))))
			return new InputError({ field: 'Sampling', message: 'Temperature > 0, top-k a positive integer, top-p in (0, 1].' });
		return {
			kind: 'generate' as const,
			session_id: crypto.randomUUID(),
			checkpoint_id: primary,
			prompt,
			loops,
			compare_with: compare.filter((id) => id !== primary).slice(0, 3),
			generation_json: generationJson({
				maxNewTokens,
				reportCandidates,
				loopCount: loops,
				cachedPrefix,
				sampling: { mode, temperature, topK: k, topP: p, seed, repetitionPenalty, repetitionWindow }
			}),
			requires_cuda: false
		};
	};

	let key = $state(newIdempotencyKey('generate'));
	const generate = action((input: ReturnType<typeof envelope>) =>
		input instanceof InputError ? Effect.fail(input) : api.submitGenerate(input, key)
	);
	const jobId = $derived(generate.result?.id ?? null);
	const job = remote(() => (jobId ? api.job(jobId) : null), { intervalMs: 1500 });
	let telemetry = $state.raw<RunTelemetry | null>(null);
	$effect(() => {
		if (!jobId) return;
		const live = new RunTelemetry();
		telemetry = live;
		return live.connect({ jobId, stream: 'samples', replay: 'full' });
	});
	const results = $derived(telemetry ? outputs(telemetry.samples) : []);
	const cancel = action((id: string) => api.cancelJob(id, 'Generation cancelled in Studio'), () => job.refresh());

	const submit = () => {
		// Every request is a new session and cache; never resume an earlier one.
		key = newIdempotencyKey('generate');
		telemetry = null;
		generate.reset();
		generate.run(envelope());
	};
	let inspectToken = $state<{ output: number; index: number } | null>(null);
	const selectedToken = $derived(
		inspectToken ? results.find((output) => output.index === inspectToken?.output)?.tokens.find((token) => token.index === inspectToken?.index) : undefined
	);
</script>

<PageHeader
	title="Playground"
	description="Continue a prompt from verified checkpoints on the worker. Tokens stream with their probabilities; side-by-side comparisons share one set of sampling settings."
/>

<div class="grid gap-4 xl:grid-cols-[24rem_1fr]">
	<Panel title="Request">
		<RemoteView remote={catalog} what="checkpoints">
			{#snippet children(entries)}
				{#if entries.length === 0}
					<Empty title="No verified checkpoint">Train a run first; its checkpoints appear here.</Empty>
				{:else}
					<form
						class="flex flex-col gap-3 text-sm"
						onsubmit={(event) => {
							event.preventDefault();
							submit();
						}}
					>
						<label class="space-y-1"><span class="font-medium">Checkpoint</span>
							<select bind:value={primary} required class="bg-background w-full rounded-md border px-2 py-1 text-xs">
								<option value="" disabled>Choose</option>
								{#each entries as item (item.checkpoint.id)}<option value={item.checkpoint.id}>{describeEntry(item)}</option>{/each}
							</select></label
						>
						<fieldset class="space-y-1">
							<legend class="font-medium">Compare with (same settings, ≤ 3)</legend>
							<div class="max-h-28 overflow-auto rounded-md border p-1 text-xs">
								{#each entries.filter((item) => item.checkpoint.id !== primary) as item (item.checkpoint.id)}
									<label class="flex items-center gap-2"
										><input type="checkbox" value={item.checkpoint.id} bind:group={compare} disabled={!compare.includes(item.checkpoint.id) && compare.length >= 3} />
										{describeEntry(item)}</label
									>
								{/each}
							</div>
						</fieldset>
						<label class="space-y-1"><span class="font-medium">Prompt (continuation)</span>
							<textarea bind:value={prompt} rows="4" class="bg-background w-full rounded-md border p-2 font-mono text-xs"></textarea></label
						>
						<div class="grid grid-cols-2 gap-2">
							<label class="space-y-1"><span class="font-medium">Max new tokens</span>
								<input type="number" min="1" max={caps?.max_generation_tokens ?? 512} bind:value={maxNewTokens} class="bg-background w-full rounded-md border px-2 py-1" /></label
							>
							<label class="space-y-1"><span class="font-medium">Candidates shown</span>
								<input type="number" min="0" max="32" bind:value={reportCandidates} class="bg-background w-full rounded-md border px-2 py-1" /></label
							>
						</div>
						<fieldset class="flex gap-3">
							<legend class="font-medium">Selection</legend>
							<label class="flex items-center gap-1"><input type="radio" bind:group={mode} value="greedy" /> Greedy</label>
							<label class="flex items-center gap-1"><input type="radio" bind:group={mode} value="stochastic" /> Sampled</label>
						</fieldset>
						{#if mode === 'stochastic'}
							<div class="grid grid-cols-3 gap-2">
								<label class="space-y-1"><span class="text-xs font-medium">Temperature</span>
									<input type="number" step="0.05" min="0.05" bind:value={temperature} class="bg-background w-full rounded-md border px-2 py-1" /></label
								>
								<label class="space-y-1"><span class="text-xs font-medium">Top-k</span>
									<input bind:value={topK} inputmode="numeric" placeholder="off" class="bg-background w-full rounded-md border px-2 py-1" /></label
								>
								<label class="space-y-1"><span class="text-xs font-medium">Top-p</span>
									<input bind:value={topP} inputmode="decimal" placeholder="off" class="bg-background w-full rounded-md border px-2 py-1" /></label
								>
							</div>
						{/if}
						<div class="grid grid-cols-3 gap-2">
							<label class="space-y-1"><span class="text-xs font-medium">Seed</span>
								<input type="number" min="0" bind:value={seed} class="bg-background w-full rounded-md border px-2 py-1" /></label
							>
							<label class="space-y-1"><span class="text-xs font-medium">Repetition penalty</span>
								<input type="number" step="0.05" min="1" bind:value={repetitionPenalty} class="bg-background w-full rounded-md border px-2 py-1" /></label
							>
							<label class="space-y-1"><span class="text-xs font-medium">Window (tokens)</span>
								<input type="number" min="0" bind:value={repetitionWindow} class="bg-background w-full rounded-md border px-2 py-1" /></label
							>
						</div>
						<label class="space-y-1"
							><span class="font-medium">Loop count {depth ? `(1–${depth.bound}; trained ${depth.min === depth.max ? `R = ${depth.min}` : `R ∈ [${depth.min}, ${depth.max}]`})` : '(Loop models only)'}</span>
							<input bind:value={loopCount} inputmode="numeric" disabled={!depth} placeholder={depth ? String(depth.max) : 'dense model'} class="bg-background w-full rounded-md border px-2 py-1" /></label
						>
						{#if extrapolating}
							<p role="alert" class="text-warning text-xs">
								R = {loops} is outside the trained depth. This extrapolates beyond what the model was trained for and costs more compute; it is
								not a quality setting.
							</p>
						{/if}
						<label class="flex items-center gap-2"><input type="checkbox" bind:checked={cachedPrefix} /> KV cache (prefill once, then one token per step)</label>
						<Button type="submit" disabled={!gate.allowed || generate.pending || (job.value !== undefined && !isTerminal(job.value.status))}>
							{generate.pending ? 'Submitting…' : 'Generate'}
						</Button>
						<GateNote {gate} />
						{#if generate.error}<Failure error={generate.error} title="Generation was not admitted" />{/if}
					</form>
				{/if}
			{/snippet}
		</RemoteView>
	</Panel>

	<div class="flex min-w-0 flex-col gap-4">
		{#if !generate.result}
			<Panel title="Output"><Empty title="No generation yet">Outputs stream here as the worker produces them.</Empty></Panel>
		{:else}
			<div class="flex flex-wrap items-center gap-3 text-sm">
				<span>Job <Id id={generate.result.id} href={resolve('/jobs/[id]', { id: generate.result.id })} /></span>
				{#if job.value}<StatusBadge status={job.value.status} />{/if}
				{#if telemetry}<span role="status" aria-live="polite" class="text-muted-foreground text-xs">{describeStatus(telemetry.status)}</span>{/if}
				{#if job.value && !isTerminal(job.value.status) && !job.value.cancel_requested}
					<Button size="sm" variant="destructive" onclick={() => job.value && cancel.run(job.value.id)}>Cancel generation</Button>
				{/if}
			</div>
			{#if cancel.error}<Failure error={cancel.error} />{/if}
			{#if job.value?.status === 'failed'}<p class="text-destructive text-sm">The worker reported a failure; see the job page.</p>{/if}
			<div class={['grid gap-4', results.length > 1 && 'lg:grid-cols-2']}>
				{#each results as output (output.index)}
					<Panel title={`Checkpoint ${output.checkpointId.slice(0, 8)}`} description={output.index === 0 ? 'primary' : `comparison ${output.index}`}>
						{#if output.start?.outside_training_depth}<p class="text-warning text-xs">Worker reports this depth is outside the trained range.</p>{/if}
						<p class="bg-muted/30 rounded-md p-2 font-mono text-sm whitespace-pre-wrap">
							<span class="text-muted-foreground">{prompt}</span>{#each output.tokens as token (token.index)}<button
									type="button"
									class="hover:bg-info/20 focus-visible:bg-info/20 rounded-sm"
									title={`p = ${real(token.selected.probability, 3)} · log p = ${real(token.log_probability, 3)}`}
									onclick={() => (inspectToken = { output: output.index, index: token.index })}>{token.text}</button
								>{/each}
						</p>
						{#if output.stop}
							<dl class="text-muted-foreground grid grid-cols-2 gap-x-3 text-xs">
								<dt>Stop reason</dt><dd class="text-foreground">{label(output.stop.stop_reason)}</dd>
								<dt>Tokens</dt><dd>{output.stop.generated_token_ids.length}</dd>
								<dt>First token latency</dt><dd>{output.stop.first_token_latency_us == null ? '—' : `${real(output.stop.first_token_latency_us / 1000, 3)} ms`}</dd>
								<dt>Elapsed</dt><dd>{real(output.stop.elapsed_us / 1000, 4)} ms</dd>
								<dt>Throughput</dt><dd>{output.stop.tokens_per_second == null ? '—' : `${real(output.stop.tokens_per_second, 3)} tokens/s`}</dd>
								<dt>Mean log-probability</dt><dd>{output.stop.logprob_mean == null ? '—' : real(output.stop.logprob_mean, 3)}</dd>
								<dt>KV cache</dt><dd>{bytes(output.stop.cache_bytes)}</dd>
								<dt>Loop count</dt><dd>{output.stop.loop_count ?? 'dense'}</dd>
							</dl>
						{:else}
							<p class="text-muted-foreground text-xs">{output.tokens.length} tokens so far…</p>
						{/if}
					</Panel>
				{/each}
			</div>
			{#if selectedToken}
				<Panel title={`Token ${selectedToken.index}: ${JSON.stringify(selectedToken.text)}`} description="Post-filter probabilities of the reported candidates (sum may be < 1)">
					<table class="w-full font-mono text-xs">
						<caption class="sr-only">Candidates</caption>
						<thead class="text-muted-foreground text-left"><tr><th scope="col">Token ID</th><th scope="col" class="text-right">Logit</th><th scope="col" class="text-right">Probability</th></tr></thead>
						<tbody>
							{#each selectedToken.candidates as candidate (candidate.token_id)}
								<tr class={['border-t', candidate.token_id === selectedToken.selected.token_id && 'font-semibold']}>
									<td>{candidate.token_id}{candidate.token_id === selectedToken.selected.token_id ? ' (selected)' : ''}</td>
									<td class="text-right">{real(candidate.logit, 4)}</td>
									<td class="text-right">{real(candidate.probability, 4)}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</Panel>
			{/if}
		{/if}
	</div>
</div>
