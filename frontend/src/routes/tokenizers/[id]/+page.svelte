<script lang="ts">
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
	import { Effect, Schema } from 'effect';
	import type { Token } from '#lib/api/contract.js';
	import * as api from '#lib/api/endpoints.js';
	import { TokenizerManifest } from '#lib/api/manifests.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { runOutcome } from '#lib/api/runtime.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import BarChart from '#lib/components/studio/BarChart.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { count, label, real, utc } from '#lib/format.js';
	import { tokenText } from '#lib/tokens.js';

	const PAGE = 100;
	const tokenizerId = $derived(page.params.id ?? '');
	const tokenizer = remote(() => api.tokenizer(tokenizerId), { intervalMs: 5000 });
	const manifest = $derived.by(() => {
		if (!tokenizer.value) return null;
		const decoded = Schema.decodeUnknownOption(TokenizerManifest)(tokenizer.value.manifest_json);
		return decoded._tag === 'Some' ? decoded.value : null;
	});
	const ready = $derived(tokenizer.value?.status === 'ready');

	// Token bytes cache: pages of the vocabulary listing, which is ordered by token ID.
	let known = $state.raw(new Map<number, Token>());
	const loadTokens = async (ids: readonly number[]) => {
		const pages = [...new Set(ids.filter((id) => !known.has(id)).map((id) => Math.floor(id / 500) * 500))];
		if (pages.length === 0) return;
		const outcome = await runOutcome(
			Effect.forEach(pages, (offset) => api.vocabulary(tokenizerId, { offset, limit: 500 }), { concurrency: 2 })
		);
		if (!outcome.ok) return;
		const next = new Map(known);
		for (const listing of outcome.value) for (const token of listing.items) next.set(token.id, token);
		known = next;
	};

	// Encode / decode
	let text = $state('Once upon a time, a fox said “héllo”. 🦊');
	const encode = action((input: string) => api.encode(tokenizerId, input), (result) => loadTokens(result.token_ids));
	let idsText = $state('');
	let allowSpecial = $state(false);
	const parsedIds = $derived(
		idsText
			.split(/[\s,]+/)
			.filter(Boolean)
			.map(Number)
	);
	const idsValid = $derived(parsedIds.length > 0 && parsedIds.length <= 4096 && parsedIds.every((id) => Number.isInteger(id) && id >= 0 && id <= 65535));
	const decode = action((input: { ids: readonly number[]; special: boolean }) => api.decode(tokenizerId, input.ids, input.special));

	// Vocabulary and merges
	let vocabOffset = $state(0);
	let search = $state('');
	const vocabulary = remote(() => (ready ? api.vocabulary(tokenizerId, { offset: vocabOffset, limit: PAGE }) : null));
	const visibleVocabulary = $derived(
		(vocabulary.value?.items ?? []).filter((token) => !search || tokenText(token.bytes).text.toLowerCase().includes(search.toLowerCase()))
	);
	let mergeOffset = $state(0);
	const merges = remote(() => (ready ? api.merges(tokenizerId, { offset: mergeOffset, limit: PAGE }) : null));
	$effect(() => {
		const items = merges.value?.items;
		if (items) loadTokens(items.flatMap((merge) => [merge.left, merge.right, merge.new_id]));
	});
	const show = (id: number) => {
		const token = known.get(id);
		return token ? tokenText(token.bytes).text : `#${id}`;
	};
</script>

<RemoteView remote={tokenizer} what="tokenizer">
	{#snippet children(current)}
		<PageHeader title={current.name} description={`Tokenizer ${current.id}`}>
			{#snippet actions()}<StatusBadge status={current.status} />{/snippet}
		</PageHeader>

		<div class="grid gap-4 xl:grid-cols-[22rem_1fr]">
			<Panel title="Configuration">
				{#if manifest}
					<Kv>
						<KvItem term="Vocabulary">{count(manifest.vocab_size)} tokens</KvItem>
						<KvItem term="Merges">{count(manifest.merge_count)}</KvItem>
						<KvItem term="Profile">{label(manifest.profile)}</KvItem>
						<KvItem term="Byte IDs">{manifest.byte_ids}</KvItem>
						<KvItem term="Trained">{manifest.trained_at ? utc(manifest.trained_at) : '—'}</KvItem>
						<KvItem term="Source dataset">
							{#if current.dataset_id}<Id id={current.dataset_id} href={resolve('/datasets/[id]', { id: current.dataset_id })} />{:else}—{/if}
						</KvItem>
						<KvItem term="tokenizer.json"><span class="font-mono text-xs break-all">{manifest.tokenizer_json_sha256}</span></KvItem>
						<KvItem term="Pre-tokenizer"><code class="font-mono text-xs break-all">{manifest.pretokenizer_regex}</code></KvItem>
					</Kv>
					<div>
						<p class="text-muted-foreground mb-1 text-xs">Special tokens</p>
						<ul class="flex flex-wrap gap-1">
							{#each Object.entries(manifest.special_tokens) as [role, token] (role)}
								<li class="border-info/40 text-info rounded border px-1.5 font-mono text-xs" title={role}>{token}</li>
							{/each}
						</ul>
					</div>
				{:else}
					<p class="text-muted-foreground text-sm">The manifest is available once training completes.</p>
				{/if}
			</Panel>

			<Panel title="Encode" description="Runs the persisted tokenizer on the server (≤ 16384 bytes)">
				<form
					class="flex flex-col gap-2"
					onsubmit={(event) => {
						event.preventDefault();
						encode.run(text);
					}}
				>
					<label for="encode-text" class="text-sm font-medium">Text</label>
					<textarea id="encode-text" bind:value={text} rows="3" maxlength={16384} class="bg-background rounded-md border p-2 font-mono text-sm"></textarea>
					<Button type="submit" class="w-fit" disabled={!ready || encode.pending}>{encode.pending ? 'Encoding…' : 'Encode'}</Button>
				</form>
				{#if encode.error}<Failure error={encode.error} />{/if}
				{#if encode.result}
					{@const result = encode.result}
					<p class="text-sm" role="status">
						{count(result.text_bytes)} UTF-8 bytes → {count(result.token_count)} tokens ·
						<strong>{result.token_count === 0 ? '—' : real(result.text_bytes / result.token_count, 3)} bytes/token</strong>
					</p>
					<ol aria-label="Tokens" class="flex flex-wrap gap-1">
						{#each result.token_ids as id, index (index)}
							{@const token = known.get(id)}
							{@const rendered = token ? tokenText(token.bytes) : null}
							<li
								class={[
									'flex flex-col items-center rounded border px-1.5 py-0.5 font-mono text-xs',
									token?.is_special ? 'border-info/50 bg-info/10' : rendered && !rendered.utf8 ? 'border-warning/60 bg-warning/10' : 'bg-muted/40'
								]}
								title={rendered ? `bytes ${rendered.hex}` : undefined}
							>
								<span>{rendered?.text ?? '…'}</span>
								<span class="text-muted-foreground text-[0.65rem]">{id}</span>
							</li>
						{/each}
					</ol>
					<p class="text-muted-foreground text-xs">
						␠ space, ↵ newline. Tokens outlined amber are byte fragments of a multibyte UTF-8 character, shown as hex; blue are special
						tokens.
					</p>
					<Button size="sm" variant="outline" class="w-fit" onclick={() => (idsText = result.token_ids.join(' '))}>Copy IDs to decoder</Button>
				{/if}
			</Panel>
		</div>

		<Panel title="Decode" description="Token IDs back to text; special tokens are refused unless allowed">
			<form
				class="flex flex-wrap items-end gap-3"
				onsubmit={(event) => {
					event.preventDefault();
					if (idsValid) decode.run({ ids: parsedIds, special: allowSpecial });
				}}
			>
				<label class="min-w-64 flex-1 space-y-1 text-sm"
					><span class="font-medium">Token IDs (space or comma separated, ≤ 4096)</span>
					<input bind:value={idsText} class="bg-background w-full rounded-md border px-2 py-1 font-mono" aria-invalid={idsText !== '' && !idsValid} /></label
				>
				<label class="flex items-center gap-2 text-sm"><input type="checkbox" bind:checked={allowSpecial} /> Allow special tokens</label>
				<Button type="submit" disabled={!ready || !idsValid || decode.pending}>Decode</Button>
			</form>
			{#if idsText !== '' && !idsValid}<p class="text-warning text-xs">Use whole numbers from 0 to 65535.</p>{/if}
			{#if decode.error}<Failure error={decode.error} />{/if}
			{#if decode.result}<pre class="bg-muted/40 rounded-md p-2 text-sm whitespace-pre-wrap">{decode.result.text}</pre>{/if}
		</Panel>

		<div class="grid gap-4 xl:grid-cols-2">
			<Panel title="Vocabulary" description={`Token IDs ${vocabOffset}–${vocabOffset + PAGE - 1}`}>
				{#snippet actions()}
					<input bind:value={search} placeholder="Filter this page" aria-label="Filter vocabulary page" class="bg-background w-36 rounded-md border px-2 py-1 text-xs" />
				{/snippet}
				<RemoteView remote={vocabulary} what="vocabulary">
					{#snippet children(listing)}
						<ul class="grid max-h-96 grid-cols-2 gap-1 overflow-auto sm:grid-cols-3">
							{#each visibleVocabulary as token (token.id)}
								{@const rendered = tokenText(token.bytes)}
								<li class="flex items-center justify-between gap-2 rounded border px-2 py-0.5 font-mono text-xs" title={`bytes ${rendered.hex}`}>
									<span class={[token.is_special && 'text-info', !rendered.utf8 && 'text-warning']}>{rendered.text}{token.truncated ? '…' : ''}</span>
									<span class="text-muted-foreground">{token.id}</span>
								</li>
							{/each}
						</ul>
						<nav aria-label="Vocabulary pages" class="flex gap-2 text-xs">
							<Button size="xs" variant="outline" disabled={vocabOffset === 0} onclick={() => (vocabOffset = Math.max(0, vocabOffset - PAGE))}>Previous</Button>
							<Button size="xs" variant="outline" disabled={listing.items.length < PAGE} onclick={() => (vocabOffset += PAGE)}>Next</Button>
						</nav>
					{/snippet}
				</RemoteView>
			</Panel>

			<Panel title="Merges" description="Merge order (rank) and pair frequency when the merge was learned">
				<RemoteView remote={merges} what="merges">
					{#snippet children(listing)}
						{#if listing.items.length === 0}
							<p class="text-muted-foreground text-sm">No merges on this page.</p>
						{:else}
							<BarChart
								title="Pair count at merge"
								categories={listing.items.map((merge) => `#${merge.rank} ${show(merge.new_id)}`)}
								series={[{ name: 'pair count', values: listing.items.map((merge) => merge.count_at_merge) }]}
								xName="merge (rank and result)"
								yName="occurrences in train split"
								source="GET /tokenizers/:id/merges"
								class="h-48"
							/>
							<ol class="max-h-72 overflow-auto font-mono text-xs">
								{#each listing.items as merge (merge.rank)}
									<li class="flex gap-2 border-t py-0.5">
										<span class="text-muted-foreground w-10 text-right">#{merge.rank}</span>
										<span>{show(merge.left)} + {show(merge.right)} → {show(merge.new_id)}</span>
										<span class="text-muted-foreground ml-auto">{count(merge.count_at_merge)}×</span>
									</li>
								{/each}
							</ol>
						{/if}
						<nav aria-label="Merge pages" class="flex gap-2 text-xs">
							<Button size="xs" variant="outline" disabled={mergeOffset === 0} onclick={() => (mergeOffset = Math.max(0, mergeOffset - PAGE))}>Previous</Button>
							<Button size="xs" variant="outline" disabled={listing.items.length < PAGE} onclick={() => (mergeOffset += PAGE)}>Next</Button>
						</nav>
					{/snippet}
				</RemoteView>
			</Panel>
		</div>
	{/snippet}
</RemoteView>
