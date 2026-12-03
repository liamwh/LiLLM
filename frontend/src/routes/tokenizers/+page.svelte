<script lang="ts">
	import { resolve } from '$app/paths';
	import { Schema } from 'effect';
	import * as api from '#lib/api/endpoints.js';
	import { TokenizerManifest } from '#lib/api/manifests.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { age, count, label } from '#lib/format.js';
	import { useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const tokenizers = remote(() => api.tokenizers({ limit: 200 }), { intervalMs: 5000 });
	const facts = (manifest: unknown) => {
		const decoded = Schema.decodeUnknownOption(TokenizerManifest)(manifest);
		return decoded._tag === 'Some' ? decoded.value : null;
	};
</script>

<PageHeader
	title="Tokenizers"
	description="Byte-level BPE tokenizers fitted on a dataset's train split. Train one from a dataset page; open a tokenizer to encode, decode and browse its vocabulary and merges."
/>

<RemoteView remote={tokenizers} what="tokenizers">
	{#snippet children(page)}
		{#if page.items.length === 0}
			<Empty title="No tokenizer trained">
				Open a ready dataset on <a class="underline" href={resolve('/datasets')}>Datasets</a> and use “Train a tokenizer”.
			</Empty>
		{:else}
			<div class="overflow-x-auto rounded-lg border">
				<table class="w-full text-sm">
					<caption class="sr-only">Tokenizers</caption>
					<thead class="bg-muted/50 text-muted-foreground text-left text-xs">
						<tr>
							<th scope="col" class="px-3 py-2 font-medium">Name</th>
							<th scope="col" class="px-3 py-2 font-medium">Status</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Vocabulary (tokens)</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Merges</th>
							<th scope="col" class="px-3 py-2 font-medium">Profile</th>
							<th scope="col" class="px-3 py-2 font-medium">Source dataset</th>
							<th scope="col" class="px-3 py-2 font-medium">Created</th>
						</tr>
					</thead>
					<tbody>
						{#each page.items as tokenizer (tokenizer.id)}
							{@const manifest = facts(tokenizer.manifest_json)}
							<tr class="hover:bg-muted/30 border-t">
								<td class="px-3 py-2">
									<a class="underline-offset-2 hover:underline" href={resolve('/tokenizers/[id]', { id: tokenizer.id })}>{tokenizer.name}</a>
									<Id id={tokenizer.id} />
								</td>
								<td class="px-3 py-2"><StatusBadge status={tokenizer.status} /></td>
								<td class="px-3 py-2 text-right tabular-nums">{manifest ? count(manifest.vocab_size) : '—'}</td>
								<td class="px-3 py-2 text-right tabular-nums">{manifest ? count(manifest.merge_count) : '—'}</td>
								<td class="px-3 py-2">{manifest ? label(manifest.profile) : '—'}</td>
								<td class="px-3 py-2">
									{#if tokenizer.dataset_id}<Id id={tokenizer.dataset_id} href={resolve('/datasets/[id]', { id: tokenizer.dataset_id })} />{:else}—{/if}
								</td>
								<td class="text-muted-foreground px-3 py-2 text-xs">{age(tokenizer.created_at, studio.now)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{/if}
	{/snippet}
</RemoteView>
