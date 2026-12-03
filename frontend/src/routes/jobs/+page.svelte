<script lang="ts">
	import { resolve } from '$app/paths';
	import * as api from '#lib/api/endpoints.js';
	import { JobState, Operation } from '#lib/api/contract.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { age, eur, label } from '#lib/format.js';
	import { useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const PAGE = 50;
	let status = $state<typeof JobState.Type | ''>('');
	let kind = $state<typeof Operation.Type | ''>('');
	let offset = $state(0);
	const jobs = remote(
		() => api.jobs({ limit: PAGE, offset, status: status || undefined, kind: kind || undefined }),
		{ intervalMs: 3000 }
	);
	const progress = (value: unknown) => {
		if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
		const phase = 'phase' in value && typeof value.phase === 'string' ? value.phase : null;
		const done = 'completed_units' in value && typeof value.completed_units === 'number' ? value.completed_units : null;
		const total = 'total_units' in value && typeof value.total_units === 'number' ? value.total_units : null;
		return phase || done !== null ? { phase, done, total } : null;
	};
</script>

<PageHeader
	title="Jobs"
	description="The durable worker queue shared by the CLI and Studio. Every job is admitted against the electricity ledger; cancellation is a request the worker honours at its next safe point."
/>

<form class="flex flex-wrap items-end gap-3 text-sm" aria-label="Filter jobs" onsubmit={(event) => event.preventDefault()}>
	<label class="space-y-1"><span class="block text-xs font-medium">Status</span>
		<select bind:value={status} onchange={() => (offset = 0)} class="bg-background rounded-md border px-2 py-1">
			<option value="">any</option>
			{#each JobState.literals as option (option)}<option value={option}>{label(option)}</option>{/each}
		</select></label
	>
	<label class="space-y-1"><span class="block text-xs font-medium">Operation</span>
		<select bind:value={kind} onchange={() => (offset = 0)} class="bg-background rounded-md border px-2 py-1">
			<option value="">any</option>
			{#each Operation.literals as option (option)}<option value={option}>{label(option)}</option>{/each}
		</select></label
	>
</form>

<RemoteView remote={jobs} what="jobs">
	{#snippet children(page)}
		{#if page.items.length === 0}
			<Empty title={status || kind ? 'No job matches these filters' : 'The queue is empty'}>
				Submit work from Datasets, Runs, Checkpoints or the CLI.
			</Empty>
		{:else}
			<div class="overflow-x-auto rounded-lg border">
				<table class="w-full text-sm">
					<caption class="sr-only">Jobs</caption>
					<thead class="bg-muted/50 text-muted-foreground text-left text-xs">
						<tr>
							<th scope="col" class="px-3 py-2 font-medium">Job</th>
							<th scope="col" class="px-3 py-2 font-medium">Operation</th>
							<th scope="col" class="px-3 py-2 font-medium">Status</th>
							<th scope="col" class="px-3 py-2 font-medium">Progress</th>
							<th scope="col" class="px-3 py-2 font-medium">Run</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Cost cap</th>
							<th scope="col" class="px-3 py-2 font-medium">Attempt</th>
							<th scope="col" class="px-3 py-2 font-medium">Created</th>
						</tr>
					</thead>
					<tbody>
						{#each page.items as job (job.id)}
							{@const step = progress(job.progress_json)}
							<tr class="hover:bg-muted/30 border-t">
								<td class="px-3 py-2"><Id id={job.id} href={resolve('/jobs/[id]', { id: job.id })} /></td>
								<td class="px-3 py-2">{label(job.kind)}</td>
								<td class="px-3 py-2"><StatusBadge status={job.status} />{#if job.cancel_requested && job.status !== 'cancelled'}<span class="text-warning ml-1 text-xs">cancel requested</span>{/if}</td>
								<td class="text-muted-foreground px-3 py-2 text-xs">
									{#if step}{step.phase ?? ''}{#if step.done !== null} · {step.done}{step.total !== null ? ` / ${step.total}` : ''}{/if}{:else}—{/if}
								</td>
								<td class="px-3 py-2">{#if job.run_id}<Id id={job.run_id} href={resolve('/runs/[id]', { id: job.run_id })} />{:else}—{/if}</td>
								<td class="px-3 py-2 text-right font-mono text-xs">{job.max_cost_micro_eur == null ? 'none' : eur(job.max_cost_micro_eur)}</td>
								<td class="px-3 py-2 tabular-nums">{job.attempt}</td>
								<td class="text-muted-foreground px-3 py-2 text-xs">{job.created_at ? age(job.created_at, studio.now) : '—'}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<nav aria-label="Job pages" class="flex items-center gap-2 text-sm">
				<Button size="sm" variant="outline" disabled={offset === 0} onclick={() => (offset = Math.max(0, offset - PAGE))}>Previous</Button>
				<span class="text-muted-foreground">Rows {offset + 1}–{offset + page.items.length}</span>
				<Button size="sm" variant="outline" disabled={page.items.length < PAGE} onclick={() => (offset += PAGE)}>Next</Button>
			</nav>
		{/if}
	{/snippet}
</RemoteView>
