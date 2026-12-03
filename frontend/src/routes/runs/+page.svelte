<script lang="ts">
	import { resolve } from '$app/paths';
	import * as api from '#lib/api/endpoints.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { age, label } from '#lib/format.js';
	import { useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const PAGE = 50;
	let offset = $state(0);
	const runs = remote(() => api.runs({ limit: PAGE, offset }), { intervalMs: 5000 });
</script>

<PageHeader
	title="Runs"
	description="Registered training, post-training and evaluation runs with their lifecycle. Runs are registered from the CLI (`lillm run create`) so the exact recipe is immutable; open a run for live metrics, events and checkpoints."
/>

<RemoteView remote={runs} what="runs">
	{#snippet children(page)}
		{#if page.items.length === 0 && offset === 0}
			<Empty title="No runs registered">
				Register one with <code class="font-mono">lillm run create --config … --dataset … --tokenizer …</code>, then
				submit it with <code class="font-mono">lillm train pretrain --run …</code>.
			</Empty>
		{:else}
			<div class="overflow-x-auto rounded-lg border">
				<table class="w-full text-sm">
					<caption class="sr-only">Registered runs</caption>
					<thead class="bg-muted/50 text-muted-foreground text-left text-xs">
						<tr>
							<th scope="col" class="px-3 py-2 font-medium">Run</th>
							<th scope="col" class="px-3 py-2 font-medium">Status</th>
							<th scope="col" class="px-3 py-2 font-medium">Kind / stage</th>
							<th scope="col" class="px-3 py-2 font-medium">Seed</th>
							<th scope="col" class="px-3 py-2 font-medium">Attempts</th>
							<th scope="col" class="px-3 py-2 font-medium">Config digest</th>
							<th scope="col" class="px-3 py-2 font-medium">Created</th>
						</tr>
					</thead>
					<tbody>
						{#each page.items as run (run.id)}
							<tr class="hover:bg-muted/30 border-t">
								<td class="px-3 py-2"><Id id={run.id} href={resolve('/runs/[id]', { id: run.id })} /></td>
								<td class="px-3 py-2"><StatusBadge status={run.status} /></td>
								<td class="px-3 py-2">{label(run.kind)}{run.stage !== run.kind ? ` / ${run.stage}` : ''}</td>
								<td class="px-3 py-2 font-mono text-xs">{run.seed}</td>
								<td class="px-3 py-2 tabular-nums">{run.attempt_count}</td>
								<td class="px-3 py-2 font-mono text-xs" title={run.config_digest}>{run.config_digest.slice(0, 12)}</td>
								<td class="text-muted-foreground px-3 py-2 text-xs">{age(run.created_at, studio.now)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<nav aria-label="Run pages" class="flex items-center gap-2 text-sm">
				<button
					class="rounded-md border px-2 py-1 disabled:opacity-50"
					disabled={offset === 0}
					onclick={() => (offset = Math.max(0, offset - PAGE))}>Previous</button
				>
				<span class="text-muted-foreground">Rows {offset + 1}–{offset + page.items.length}</span>
				<button
					class="rounded-md border px-2 py-1 disabled:opacity-50"
					disabled={page.items.length < PAGE}
					onclick={() => (offset += PAGE)}>Next</button
				>
			</nav>
		{/if}
	{/snippet}
</RemoteView>
