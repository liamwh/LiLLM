<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import * as api from '#lib/api/endpoints.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import CompareRuns from '#lib/components/studio/CompareRuns.svelte';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { eur, label, utc } from '#lib/format.js';
	import { isJsonObject } from '#lib/json.js';

	const experimentId = $derived(page.params.id ?? '');
	const experiment = remote(() => api.experiment(experimentId), { intervalMs: 8000 });
	const runs = remote(() => api.runs({ limit: 500 }), { intervalMs: 8000 });
	const bound = $derived((runs.value?.items ?? []).filter((run) => run.experiment_id === experimentId));
	const config = $derived(experiment.value && isJsonObject(experiment.value.config_json) ? experiment.value.config_json : {});
	const candidates = $derived(Array.isArray(config.candidates) ? config.candidates.filter(isJsonObject) : []);
	const text = (value: unknown) => (typeof value === 'string' || typeof value === 'number' ? String(value) : '—');
</script>

<RemoteView remote={experiment} what="experiment">
	{#snippet children(current)}
		<PageHeader title={text(config.name)} description={text(config.objective)}>
			{#snippet actions()}<StatusBadge status={current.status} />{/snippet}
		</PageHeader>
		<div class="grid gap-4 xl:grid-cols-2">
			<Panel title="Plan">
				<Kv>
					<KvItem term="Experiment"><span class="font-mono text-xs">{current.id}</span> (v{current.version})</KvItem>
					{#if current.parent_id}<KvItem term="Parent"><Id id={current.parent_id} href={resolve('/experiments/[id]', { id: current.parent_id })} /></KvItem>{/if}
					<KvItem term="Protocol">{isJsonObject(config.protocol) ? label(text(config.protocol.kind)) : 'none'}</KvItem>
					<KvItem term="Selection rule">{label(text(current.selection_rule))}</KvItem>
					<KvItem term="Allocation">{eur(current.allocated_cost_micro_eur)} (ceiling, not an approval)</KvItem>
					<KvItem term="Registered">{utc(current.created_at)}</KvItem>
				</Kv>
				<details class="text-xs"><summary class="cursor-pointer">Frozen plan JSON</summary><pre class="bg-muted/40 overflow-x-auto rounded p-2">{JSON.stringify(current.config_json, null, 2)}</pre></details>
			</Panel>
			<Panel title="Candidates and runs">
				<ol class="divide-y text-sm">
					{#each candidates as candidate, index (index)}
						<li class="py-1.5">
							<p>
								<span class="font-medium">Candidate {index + 1}</span> · model <span class="font-mono text-xs">{text(candidate.model_config_digest).slice(0, 12)}</span>
								· seed {text(candidate.seed)} · cap {typeof candidate.cost_cap_micro_eur === 'number' ? eur(candidate.cost_cap_micro_eur) : '—'}
							</p>
						</li>
					{/each}
				</ol>
				{#if bound.length === 0}
					<p class="text-muted-foreground text-sm">No run is bound to this experiment yet (<code>lillm run create --experiment {current.id}</code>).</p>
				{:else}
					<ul class="flex flex-col gap-1 text-sm">
						{#each bound as run (run.id)}
							<li class="flex items-center gap-2"><Id id={run.id} href={resolve('/runs/[id]', { id: run.id })} /><StatusBadge status={run.status} /><span class="font-mono text-xs">{run.config_digest.slice(0, 12)}</span></li>
						{/each}
					</ul>
				{/if}
			</Panel>
		</div>
		<Panel title="Comparison" description="Actual recorded metrics of the bound runs, failures included">
			{#if bound.length === 0}
				<Empty title="Nothing to compare yet" />
			{:else}
				<CompareRuns runs={bound} group={`experiment-${current.id}`} />
			{/if}
		</Panel>
	{/snippet}
</RemoteView>
