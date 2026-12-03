<script lang="ts">
	import { resolve } from '$app/paths';
	import { Schema } from 'effect';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { DatasetManifest } from '#lib/api/manifests.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import GateNote from '#lib/components/studio/GateNote.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import SubmissionResult from '#lib/components/studio/SubmissionResult.svelte';
	import { age, bytes, count } from '#lib/format.js';
	import { JobSubmission } from '#lib/jobs.svelte.js';
	import { cpuGate, parseEurToMicro, useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const datasets = remote(() => api.datasets({ limit: 200 }), { intervalMs: 4000 });

	let source = $state<'fixture' | 'tiny_stories'>('fixture');
	let maxBytes = $state('');
	let maxCost = $state('');
	const gate = $derived(cpuGate(studio.capabilities.value, 'download_dataset'));
	const submission = new JobSubmission('download', 'jobs', () => datasets.refresh());

	const envelope = () => {
		const cap = maxCost.trim() === '' ? null : parseEurToMicro(maxCost);
		if (cap === null && maxCost.trim() !== '')
			return new InputError({ field: 'Maximum cost', message: 'Use a positive decimal amount in EUR with at most six decimals.' });
		const limit = maxBytes.trim() === '' ? null : Number(maxBytes);
		if (limit !== null && (!Number.isSafeInteger(limit) || limit <= 0))
			return new InputError({ field: 'Maximum bytes', message: 'Use a positive whole number of bytes.' });
		return {
			kind: 'download_dataset' as const,
			source,
			max_bytes: limit,
			max_cost_micro_eur: cap,
			requires_cuda: false
		};
	};

	const summary = (manifest: unknown) => {
		const decoded = Schema.decodeUnknownOption(DatasetManifest)(manifest);
		if (decoded._tag === 'None') return null;
		const corpus = 'corpus' in decoded.value ? decoded.value.corpus : decoded.value;
		return {
			licence: corpus.provenance.licence ?? 'unknown licence',
			source: corpus.provenance.source,
			splits: corpus.splits.map((split) => `${split.split} ${count(split.documents)} docs · ${bytes(split.text_bytes)}`)
		};
	};
</script>

<PageHeader
	title="Datasets"
	description="Pinned corpora with provenance, licence and frozen splits. Import, tokenizer training and preparation run on the worker and are charged to the electricity ledger."
/>

<div class="grid gap-4 xl:grid-cols-[1fr_22rem]">
	<RemoteView remote={datasets} what="datasets">
		{#snippet children(page)}
			{#if page.items.length === 0}
				<Empty title="No dataset imported">Import the offline fixture corpus to try the full workflow on CPU.</Empty>
			{:else}
				<ul class="grid gap-3 md:grid-cols-2">
					{#each page.items as dataset (dataset.id)}
						{@const facts = summary(dataset.manifest_json)}
						<li class="bg-card rounded-lg border p-3">
							<div class="flex items-center justify-between gap-2">
								<a href={resolve('/datasets/[id]', { id: dataset.id })} class="font-medium underline-offset-2 hover:underline"
									>{dataset.name}</a
								>
								<StatusBadge status={dataset.status} />
							</div>
							<p class="text-muted-foreground mt-1 text-xs">
								<Id id={dataset.id} /> · imported {age(dataset.created_at, studio.now)}
							</p>
							{#if facts}
								<p class="mt-2 text-xs">{facts.source} · {facts.licence}</p>
								<ul class="text-muted-foreground mt-1 text-xs">
									{#each facts.splits as line (line)}<li>{line}</li>{/each}
								</ul>
							{:else if dataset.status === 'ready'}
								<p class="text-warning mt-2 text-xs">Manifest does not match the expected corpus format.</p>
							{/if}
						</li>
					{/each}
				</ul>
			{/if}
		{/snippet}
	</RemoteView>

	<Panel title="Import a dataset" description="Submits a download_dataset job">
		<form
			class="flex flex-col gap-3 text-sm"
			onsubmit={(event) => {
				event.preventDefault();
				submission.action.run(envelope());
			}}
		>
			<fieldset class="space-y-1">
				<legend class="font-medium">Source</legend>
				<label class="flex items-start gap-2"
					><input type="radio" name="source" value="fixture" bind:group={source} class="mt-1" />
					<span>Offline fixture corpus <span class="text-muted-foreground block text-xs">Small, Apache-2.0, bundled; no network.</span></span></label
				>
				<label class="flex items-start gap-2"
					><input type="radio" name="source" value="tiny_stories" bind:group={source} class="mt-1" />
					<span
						>TinyStories (pinned revision)
						<span class="text-muted-foreground block text-xs">Downloads from Hugging Face; needs network and disk.</span></span
					></label
				>
			</fieldset>
			<label class="space-y-1">
				<span class="font-medium">Maximum download (bytes, optional)</span>
				<input bind:value={maxBytes} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" />
			</label>
			<label class="space-y-1">
				<span class="font-medium">Maximum cost (EUR, optional)</span>
				<input bind:value={maxCost} inputmode="decimal" placeholder="e.g. 0.01" class="bg-background w-full rounded-md border px-2 py-1" />
				<span class="text-muted-foreground block text-xs">The ledger reserves against the unheld budget; the server enforces it.</span>
			</label>
			<Button type="submit" disabled={!gate.allowed || submission.action.pending || submission.action.result !== undefined} aria-describedby="import-gate">
				{submission.action.pending ? 'Submitting…' : 'Import'}
			</Button>
			<GateNote {gate} id="import-gate" />
			<SubmissionResult {submission} />
		</form>
	</Panel>
</div>
