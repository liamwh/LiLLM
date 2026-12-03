<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { Schema } from 'effect';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { DatasetManifest, lengthBinLabels } from '#lib/api/manifests.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import BarChart from '#lib/components/studio/BarChart.svelte';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import GateNote from '#lib/components/studio/GateNote.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import SubmissionResult from '#lib/components/studio/SubmissionResult.svelte';
	import { bytes, count, utc } from '#lib/format.js';
	import { JobSubmission } from '#lib/jobs.svelte.js';
	import { cpuGate, parseEurToMicro, useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const datasetId = $derived(page.params.id ?? '');
	const dataset = remote(() => api.dataset(datasetId), { intervalMs: 5000 });
	const tokenizers = remote(() => api.tokenizers({ limit: 500 }), { intervalMs: 5000 });

	const manifest = $derived.by(() => {
		if (!dataset.value) return null;
		const decoded = Schema.decodeUnknownOption(DatasetManifest)(dataset.value.manifest_json);
		if (decoded._tag === 'None') return null;
		return 'corpus' in decoded.value ? decoded.value.corpus : decoded.value;
	});
	const ready = $derived(dataset.value?.status === 'ready');
	const readyTokenizers = $derived((tokenizers.value?.items ?? []).filter((item) => item.status === 'ready'));
	const ownTokenizers = $derived((tokenizers.value?.items ?? []).filter((item) => item.dataset_id === datasetId));

	// Samples
	let split = $state<'train' | 'validation' | 'test'>('train');
	let sampleLimit = $state(5);
	const samples = remote(() => (ready ? api.datasetSamples(datasetId, split, sampleLimit) : null));

	// Train tokenizer
	let vocab = $state('4096');
	let profile = $state<'lillm_default' | 'qwen2'>('lillm_default');
	let tokenizerDocs = $state('');
	let tokenizerCost = $state('');
	const tokenizerGate = $derived(cpuGate(studio.capabilities.value, 'train_tokenizer'));
	const trainTokenizer = new JobSubmission('tokenizer', 'jobs', () => tokenizers.refresh());

	const positive = (text: string, field: string, max: number) => {
		if (text.trim() === '') return null;
		const value = Number(text);
		return Number.isSafeInteger(value) && value > 0 && value <= max
			? value
			: new InputError({ field, message: `Use a whole number from 1 to ${max}.` });
	};
	const cost = (text: string) => {
		if (text.trim() === '') return null;
		return parseEurToMicro(text) ?? new InputError({ field: 'Maximum cost', message: 'Use a positive EUR amount with at most six decimals.' });
	};

	const tokenizerEnvelope = () => {
		const size = positive(vocab, 'Vocabulary size', 65536);
		const docs = positive(tokenizerDocs, 'Maximum documents', 1_000_000_000);
		const cap = cost(tokenizerCost);
		for (const value of [size, docs, cap]) if (value instanceof InputError) return value;
		if (size === null || size instanceof InputError) return new InputError({ field: 'Vocabulary size', message: 'Required.' });
		return {
			kind: 'train_tokenizer' as const,
			dataset_id: datasetId,
			vocab_size: size,
			profile,
			max_documents: docs instanceof InputError ? null : docs,
			max_cost_micro_eur: cap instanceof InputError ? null : cap,
			requires_cuda: false
		};
	};

	// Prepare
	let prepareTokenizer = $state('');
	let seqLen = $state('256');
	let maxDocTokens = $state('2048');
	let prepareDocs = $state('');
	let buckets = $state('');
	let prepareCost = $state('');
	const prepareGate = $derived(cpuGate(studio.capabilities.value, 'prepare_dataset'));
	const prepare = new JobSubmission('prepare');

	const prepareEnvelope = () => {
		if (!prepareTokenizer) return new InputError({ field: 'Tokenizer', message: 'Choose a ready tokenizer.' });
		const window = positive(seqLen, 'Sequence length', 4096);
		const docTokens = positive(maxDocTokens, 'Maximum document tokens', 32768);
		const docs = positive(prepareDocs, 'Maximum documents', 1_000_000_000);
		const bucketCount = positive(buckets, 'Difficulty buckets', 255);
		const cap = cost(prepareCost);
		for (const value of [window, docTokens, docs, bucketCount, cap]) if (value instanceof InputError) return value;
		if (typeof window !== 'number' || typeof docTokens !== 'number')
			return new InputError({ field: 'Window', message: 'Sequence length and document bound are required.' });
		if (docTokens < window)
			return new InputError({ field: 'Maximum document tokens', message: 'Must be at least the sequence length.' });
		return {
			kind: 'prepare_dataset' as const,
			dataset_id: datasetId,
			tokenizer_id: prepareTokenizer,
			seq_len: window,
			max_doc_tokens: docTokens,
			max_documents: typeof docs === 'number' ? docs : null,
			difficulty_buckets: typeof bucketCount === 'number' ? bucketCount : null,
			max_cost_micro_eur: typeof cap === 'number' ? cap : null,
			requires_cuda: false
		};
	};

	// Difficulty
	let difficultyTokenizer = $state('');
	let difficultyBuckets = $state('4');
	let difficultyRequest = $state.raw<{ tokenizer: string; buckets: number } | null>(null);
	const difficulty = remote(() =>
		difficultyRequest ? api.difficulty(datasetId, difficultyRequest.tokenizer, difficultyRequest.buckets) : null
	);
</script>

<RemoteView remote={dataset} what="dataset">
	{#snippet children(current)}
		<PageHeader title={current.name} description={`Dataset ${current.id}`}>
			{#snippet actions()}<StatusBadge status={current.status} />{/snippet}
		</PageHeader>

		{#if !manifest}
			<p class="text-warning text-sm">
				{current.status === 'ready'
					? 'The registry manifest does not match the corpus format this Studio understands.'
					: 'The manifest is published when the import job completes.'}
			</p>
		{:else}
			<div class="grid gap-4 xl:grid-cols-2">
				<Panel title="Provenance">
					<Kv>
						<KvItem term="Source">{manifest.provenance.source}</KvItem>
						<KvItem term="Origin">{manifest.provenance.url ?? 'not recorded'}</KvItem>
						<KvItem term="Revision"><span class="font-mono text-xs break-all">{manifest.provenance.revision ?? 'not recorded'}</span></KvItem>
						<KvItem term="Licence">
							{#if manifest.provenance.licence_url}
								<a class="underline" href={manifest.provenance.licence_url} rel="noreferrer external" target="_blank"
									>{manifest.provenance.licence ?? 'licence'}</a
								>
							{:else}{manifest.provenance.licence ?? 'not recorded'}{/if}
						</KvItem>
						<KvItem term="Retrieved">{manifest.provenance.retrieved_at ? utc(manifest.provenance.retrieved_at) : 'bundled (no download)'}</KvItem>
						<KvItem term="Preprocessing">{manifest.preprocessing}</KvItem>
						<KvItem term="Held-out split">{manifest.holdout.kind}</KvItem>
						<KvItem term="Format">{manifest.format}</KvItem>
					</Kv>
				</Panel>

				<Panel title="Splits, deduplication and leakage" description="Counts from the frozen corpus manifest">
					<div class="overflow-x-auto">
						<table class="w-full text-sm">
							<caption class="sr-only">Split statistics</caption>
							<thead class="text-muted-foreground text-left text-xs">
								<tr>
									<th scope="col" class="py-1 pr-3 font-medium">Split</th>
									<th scope="col" class="py-1 pr-3 text-right font-medium">Documents</th>
									<th scope="col" class="py-1 pr-3 text-right font-medium">Text</th>
									<th scope="col" class="py-1 pr-3 text-right font-medium">Duplicates removed</th>
									<th scope="col" class="py-1 pr-3 text-right font-medium">Leakage removed</th>
									<th scope="col" class="py-1 pr-3 text-right font-medium">Invalid / malformed / empty</th>
								</tr>
							</thead>
							<tbody class="tabular-nums">
								{#each manifest.splits as entry (entry.split)}
									<tr class="border-t">
										<th scope="row" class="py-1 pr-3 text-left font-medium">{entry.split}</th>
										<td class="py-1 pr-3 text-right">{count(entry.documents)}</td>
										<td class="py-1 pr-3 text-right">{bytes(entry.text_bytes)}</td>
										<td class="py-1 pr-3 text-right">{count(entry.excluded.duplicates)}</td>
										<td class="py-1 pr-3 text-right">{count(entry.excluded.leakage)}</td>
										<td class="py-1 pr-3 text-right"
											>{entry.excluded.invalid_utf8} / {entry.excluded.malformed} / {entry.excluded.empty}</td
										>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
					<p class="text-muted-foreground text-xs">Exclusions are counted when the source is scanned; ranked test exclusions are recorded on validation.</p>
				</Panel>

				<Panel title="Document length distribution" class="xl:col-span-2">
					<BarChart
						title="Documents by UTF-8 length"
						categories={lengthBinLabels}
						series={manifest.splits.map((entry) => ({ name: entry.split, values: entry.text_length_bins }))}
						xName="document length (UTF-8 bytes)"
						yName="documents"
						source="text_length_bins in the corpus manifest"
					/>
				</Panel>
			</div>
		{/if}

		<Panel title="Sample viewer" description="Bounded documents read from the stored split and verified against the manifest">
			{#snippet actions()}
				<label class="flex items-center gap-1 text-xs"
					>Split
					<select bind:value={split} class="bg-background rounded border px-1 py-0.5" disabled={!ready}>
						<option value="train">train</option><option value="validation">validation</option><option value="test">test</option>
					</select></label
				>
				<label class="flex items-center gap-1 text-xs"
					>Documents
					<select bind:value={sampleLimit} class="bg-background rounded border px-1 py-0.5" disabled={!ready}>
						{#each [1, 5, 10, 20] as option (option)}<option value={option}>{option}</option>{/each}
					</select></label
				>
			{/snippet}
			{#if !ready}
				<p class="text-muted-foreground text-sm">Samples are available once the dataset is ready.</p>
			{:else}
				<RemoteView remote={samples} what="samples">
					{#snippet children(items)}
						{#if items.length === 0}
							<p class="text-muted-foreground text-sm">This split has no documents.</p>
						{:else}
							<ol class="flex flex-col gap-2">
								{#each items as sample (sample.id)}
									<li class="rounded-md border p-2">
										<p class="text-muted-foreground mb-1 flex flex-wrap gap-x-3 font-mono text-xs">
											<span>{sample.id}</span><span>{count(sample.text_bytes)} bytes</span><span title={sample.sha256}>sha256 {sample.sha256.slice(0, 12)}</span>
											{#if sample.truncated}<span class="text-warning">display truncated to 2048 bytes</span>{/if}
										</p>
										<p class="text-sm whitespace-pre-wrap">{sample.text}</p>
									</li>
								{/each}
							</ol>
						{/if}
					{/snippet}
				</RemoteView>
			{/if}
		</Panel>

		<div class="grid gap-4 xl:grid-cols-2">
			<Panel title="Train a tokenizer" description="Byte-level BPE fitted on the train split only (train_tokenizer job)">
				<form
					class="grid gap-3 text-sm sm:grid-cols-2"
					onsubmit={(event) => {
						event.preventDefault();
						trainTokenizer.action.run(tokenizerEnvelope());
					}}
				>
					<label class="space-y-1"><span class="font-medium">Vocabulary size (tokens)</span>
						<input bind:value={vocab} inputmode="numeric" required class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<label class="space-y-1"><span class="font-medium">Profile</span>
						<select bind:value={profile} class="bg-background w-full rounded-md border px-2 py-1">
							<option value="lillm_default">LiLLM default</option><option value="qwen2">Qwen2-compatible</option>
						</select></label
					>
					<label class="space-y-1"><span class="font-medium">Maximum documents (optional)</span>
						<input bind:value={tokenizerDocs} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<label class="space-y-1"><span class="font-medium">Maximum cost (EUR, optional)</span>
						<input bind:value={tokenizerCost} inputmode="decimal" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<div class="flex flex-col gap-2 sm:col-span-2">
						<Button
							type="submit"
							class="w-fit"
							disabled={!ready || !tokenizerGate.allowed || trainTokenizer.action.pending || trainTokenizer.action.result !== undefined}
							>{trainTokenizer.action.pending ? 'Submitting…' : 'Train tokenizer'}</Button
						>
						{#if !ready}<p class="text-warning text-xs">The dataset must be ready first.</p>{/if}
						<GateNote gate={tokenizerGate} />
						<SubmissionResult submission={trainTokenizer} />
					</div>
				</form>
				{#if ownTokenizers.length > 0}
					<div class="border-t pt-2 text-sm">
						<p class="text-muted-foreground mb-1 text-xs">Tokenizers trained on this dataset</p>
						<ul class="flex flex-col gap-1">
							{#each ownTokenizers as tokenizer (tokenizer.id)}
								<li class="flex items-center gap-2">
									<a class="underline-offset-2 hover:underline" href={resolve('/tokenizers/[id]', { id: tokenizer.id })}>{tokenizer.name}</a>
									<Id id={tokenizer.id} /><StatusBadge status={tokenizer.status} />
								</li>
							{/each}
						</ul>
					</div>
				{/if}
			</Panel>

			<Panel title="Prepare token shards" description="Encode the frozen splits into training windows (prepare_dataset job)">
				<form
					class="grid gap-3 text-sm sm:grid-cols-2"
					onsubmit={(event) => {
						event.preventDefault();
						prepare.action.run(prepareEnvelope());
					}}
				>
					<label class="space-y-1 sm:col-span-2"><span class="font-medium">Tokenizer</span>
						<select bind:value={prepareTokenizer} required class="bg-background w-full rounded-md border px-2 py-1">
							<option value="" disabled>Choose a ready tokenizer</option>
							{#each readyTokenizers as tokenizer (tokenizer.id)}
								<option value={tokenizer.id}>{tokenizer.name} ({tokenizer.id.slice(0, 8)}){tokenizer.dataset_id === datasetId ? '' : ' · other dataset'}</option>
							{/each}
						</select></label
					>
					<label class="space-y-1"><span class="font-medium">Sequence length (tokens, ≤ 4096)</span>
						<input bind:value={seqLen} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<label class="space-y-1"><span class="font-medium">Max document tokens (≤ 32768)</span>
						<input bind:value={maxDocTokens} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<label class="space-y-1"><span class="font-medium">Maximum documents (optional)</span>
						<input bind:value={prepareDocs} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<label class="space-y-1"><span class="font-medium">Difficulty buckets (optional, 1–255)</span>
						<input bind:value={buckets} inputmode="numeric" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<label class="space-y-1"><span class="font-medium">Maximum cost (EUR, optional)</span>
						<input bind:value={prepareCost} inputmode="decimal" class="bg-background w-full rounded-md border px-2 py-1" /></label
					>
					<div class="flex flex-col gap-2 sm:col-span-2">
						<Button
							type="submit"
							class="w-fit"
							disabled={!ready || !prepareGate.allowed || prepare.action.pending || prepare.action.result !== undefined}
							>{prepare.action.pending ? 'Submitting…' : 'Prepare'}</Button
						>
						<GateNote gate={prepareGate} />
						<SubmissionResult submission={prepare} />
					</div>
				</form>
			</Panel>
		</div>

		<Panel title="Curriculum difficulty fit" description="Train-only difficulty buckets of a prepared collection">
			<form
				class="flex flex-wrap items-end gap-3 text-sm"
				onsubmit={(event) => {
					event.preventDefault();
					const count = Number(difficultyBuckets);
					if (difficultyTokenizer && Number.isInteger(count) && count >= 1 && count <= 255)
						difficultyRequest = { tokenizer: difficultyTokenizer, buckets: count };
				}}
			>
				<label class="space-y-1"><span class="block font-medium">Tokenizer</span>
					<select bind:value={difficultyTokenizer} class="bg-background rounded-md border px-2 py-1">
						<option value="" disabled>Choose</option>
						{#each readyTokenizers as tokenizer (tokenizer.id)}<option value={tokenizer.id}>{tokenizer.name} ({tokenizer.id.slice(0, 8)})</option>{/each}
					</select></label
				>
				<label class="space-y-1"><span class="block font-medium">Buckets</span>
					<input bind:value={difficultyBuckets} inputmode="numeric" class="bg-background w-20 rounded-md border px-2 py-1" /></label
				>
				<Button type="submit" variant="outline" disabled={!ready || !difficultyTokenizer}>Inspect</Button>
			</form>
			{#if difficultyRequest}
				{#if difficulty.value}
					{@const fit = difficulty.value}
					<p class="text-sm">
						{count(fit.eligible_documents)} eligible {fit.split} documents, {count(fit.eligible_raw_targets)} raw targets; definition
						{fit.definition}; scores digest <span class="font-mono text-xs">{fit.sha256.slice(0, 16)}</span>.
					</p>
					<BarChart
						title="Documents per difficulty bucket"
						categories={fit.bucket_counts.map((_, index) => `bucket ${index + 1}`)}
						series={[{ name: 'documents', values: fit.bucket_counts }]}
						xName="difficulty bucket (ascending)"
						yName="documents"
						source="GET /datasets/:id/difficulty"
					/>
				{:else if difficulty.error}
					<Failure error={difficulty.error} title="No difficulty fit for this selection" />
				{:else}
					<p class="text-muted-foreground text-sm">Loading…</p>
				{/if}
			{:else}
				<Empty title="Choose a tokenizer and bucket count">
					A fit exists only if the collection was prepared with the same difficulty bucket count.
				</Empty>
			{/if}
		</Panel>
	{/snippet}
</RemoteView>
