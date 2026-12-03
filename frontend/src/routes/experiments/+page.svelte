<script lang="ts">
	import { resolve } from '$app/paths';
	import { Effect, Schema } from 'effect';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { age, eur, label } from '#lib/format.js';
	import { isJsonObject } from '#lib/json.js';
	import { useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const experiments = remote(() => api.experiments({ limit: 200 }), { intervalMs: 8000 });
	const datasets = remote(() => api.datasets({ limit: 200 }));
	const tokenizers = remote(() => api.tokenizers({ limit: 200 }));
	const configs = remote(() => api.modelConfigs({ limit: 200 }));

	/** Named comparison protocols and what each holds fixed (spec §8.2, experiments/README.md). */
	const protocols = [
		['recurrence_parameter_matched', 'Dense 4 blocks vs Loop 1+2+1 at R=3: equal trainable weights, unequal logical depth'],
		['recurrence_depth_matched', 'Dense 8 blocks vs the same Loop: equal logical depth, unequal weights'],
		['recurrence_energy_matched', 'Dense vs Loop at a target wall energy and tolerance; unmatched without valid measured cuts'],
		['recurrence_variable_depth', 'Fixed vs sampled Loop depth; injection and evaluation depth unchanged'],
		['recurrence_injection', 'Same Loop without and with prelude reinjection'],
		['optimizer', 'Matrix AdamW vs hybrid Muon'],
		['joint_learning_rate_decay', '2×2 learning-rate and decay matrix'],
		['muon_semantic_split', 'Muon per projection vs per Q/K/V head'],
		['muon_orthogonalizer', 'Newton–Schulz vs Polar Express'],
		['gated_norm_stress', 'RMSNorm vs GatedNorm at one LR multiplier'],
		['gated_residual', 'Standard vs widened gated residual'],
		['conditional_memory', 'Backbone vs hashed conditional memory'],
		['fixed_tpp', 'Two dense scales at a fixed tokens-per-parameter target'],
		['curriculum', 'Shuffled windows vs train-only difficulty warmup']
	] as const;

	let protocol = $state<string>('');
	let datasetId = $state('');
	let tokenizerId = $state('');

	const skeleton = () =>
		JSON.stringify(
			{
				name: '',
				objective: '',
				allocated_cost_micro_eur: 0,
				selection_rule: 'lowest_validation_bits_per_byte',
				protocol: protocol
					? protocol === 'recurrence_energy_matched'
						? { kind: protocol, target_wall_joules: 0, tolerance_joules: 0 }
						: { kind: protocol }
					: null,
				candidates: [
					{
						model_config_digest: configs.value?.items[0]?.digest ?? '',
						dataset_id: datasetId,
						tokenizer_id: tokenizerId,
						seed: '1',
						cost_cap_micro_eur: 0,
						recipe_toml: null
					}
				]
			},
			null,
			2
		);
	let plan = $state('');
	const parsed = $derived.by(() => {
		const decoded = Schema.decodeUnknownOption(Schema.fromJsonString(Schema.Unknown))(plan);
		return decoded._tag === 'Some' && isJsonObject(decoded.value) ? decoded.value : null;
	});
	const toPlan = () =>
		parsed ? Effect.succeed(parsed) : Effect.fail(new InputError({ field: 'Plan', message: 'The plan must be a JSON object.' }));
	const dryRun = action((_: void) => Effect.flatMap(toPlan(), api.dryRunExperiment));
	let confirmed = $state(false);
	const create = action(
		(_: void) => Effect.flatMap(toPlan(), api.createExperiment),
		() => {
			confirmed = false;
			experiments.refresh();
		}
	);
	const budget = $derived(studio.energy.value?.budget_remaining_micro_eur ?? null);
</script>

<PageHeader
	title="Experiments"
	description="Frozen, versioned comparison plans. Registering a plan validates candidates and checks the allocation against the budget; it schedules nothing. Runs bind to a candidate with `lillm run create --experiment`."
/>

<RemoteView remote={experiments} what="experiments">
	{#snippet children(page)}
		{#if page.items.length === 0}
			<Empty title="No experiment registered">Draft a plan below, dry-run it, then register it.</Empty>
		{:else}
			<div class="overflow-x-auto rounded-lg border">
				<table class="w-full text-sm">
					<caption class="sr-only">Experiments</caption>
					<thead class="bg-muted/50 text-muted-foreground text-left text-xs">
						<tr>
							<th scope="col" class="px-3 py-2 font-medium">Experiment</th>
							<th scope="col" class="px-3 py-2 font-medium">Name</th>
							<th scope="col" class="px-3 py-2 font-medium">Protocol</th>
							<th scope="col" class="px-3 py-2 font-medium">Status</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Allocation</th>
							<th scope="col" class="px-3 py-2 font-medium">Version</th>
							<th scope="col" class="px-3 py-2 font-medium">Created</th>
						</tr>
					</thead>
					<tbody>
						{#each page.items as experiment (experiment.id)}
							{@const config = isJsonObject(experiment.config_json) ? experiment.config_json : {}}
							{@const kind = isJsonObject(config.protocol) && typeof config.protocol.kind === 'string' ? config.protocol.kind : null}
							<tr class="hover:bg-muted/30 border-t">
								<td class="px-3 py-2"><Id id={experiment.id} href={resolve('/experiments/[id]', { id: experiment.id })} /></td>
								<td class="px-3 py-2">{typeof config.name === 'string' ? config.name : '—'}</td>
								<td class="px-3 py-2 text-xs">{kind ? label(kind) : 'none'}</td>
								<td class="px-3 py-2"><StatusBadge status={experiment.status} /></td>
								<td class="px-3 py-2 text-right font-mono text-xs">{eur(experiment.allocated_cost_micro_eur)}</td>
								<td class="px-3 py-2">v{experiment.version}</td>
								<td class="text-muted-foreground px-3 py-2 text-xs">{age(experiment.created_at, studio.now)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{/if}
	{/snippet}
</RemoteView>

<Panel title="Draft a plan" description="Choose a named protocol and the shared data, then complete the candidates. Every field is validated by the server.">
	<div class="grid gap-3 text-sm md:grid-cols-3">
		<label class="space-y-1"><span class="font-medium">Protocol</span>
			<select bind:value={protocol} class="bg-background w-full rounded-md border px-2 py-1">
				<option value="">none (free comparison)</option>
				{#each protocols as [kind] (kind)}<option value={kind}>{label(kind)}</option>{/each}
			</select></label
		>
		<label class="space-y-1"><span class="font-medium">Dataset</span>
			<select bind:value={datasetId} class="bg-background w-full rounded-md border px-2 py-1">
				<option value="">choose</option>
				{#each (datasets.value?.items ?? []).filter((item) => item.status === 'ready') as item (item.id)}<option value={item.id}>{item.name} ({item.id.slice(0, 8)})</option>{/each}
			</select></label
		>
		<label class="space-y-1"><span class="font-medium">Tokenizer</span>
			<select bind:value={tokenizerId} class="bg-background w-full rounded-md border px-2 py-1">
				<option value="">choose</option>
				{#each (tokenizers.value?.items ?? []).filter((item) => item.status === 'ready' && (!datasetId || item.dataset_id === datasetId)) as item (item.id)}<option value={item.id}>{item.name} ({item.id.slice(0, 8)})</option>{/each}
			</select></label
		>
	</div>
	{#if protocol}
		<p class="text-muted-foreground text-xs">{protocols.find(([kind]) => kind === protocol)?.[1]}</p>
	{/if}
	<Button size="sm" variant="outline" class="w-fit" onclick={() => (plan = skeleton())}>Start plan JSON from these choices</Button>
	<label for="plan-json" class="text-sm font-medium">Plan (ExperimentInput JSON)</label>
	<textarea id="plan-json" bind:value={plan} rows="16" spellcheck="false" class="bg-background rounded-md border p-2 font-mono text-xs" aria-invalid={plan !== '' && !parsed}></textarea>
	<p class="text-muted-foreground text-xs">
		Candidates need a registered model digest (from <code>lillm train pretrain --dry-run</code>), a decimal seed, an integer cost cap in
		micro-euros and, for named protocols, the exact <code>recipe_toml</code>. Known model digests: {(configs.value?.items ?? []).map((item) => `${item.digest.slice(0, 12)} (${item.family}, ${item.parameter_count} params)`).join('; ') || 'none registered'}.
	</p>
	<div class="flex flex-wrap gap-2">
		<Button size="sm" variant="outline" disabled={!parsed || dryRun.pending} onclick={() => dryRun.run()}>Dry-run</Button>
	</div>
	{#if dryRun.error}<Failure error={dryRun.error} title="Plan rejected" />{/if}
	{#if dryRun.result}
		<div role="status" class="rounded-md border p-3 text-sm">
			<Kv>
				<KvItem term="Version">v{dryRun.result.version}</KvItem>
				<KvItem term="Candidates">{dryRun.result.candidates}</KvItem>
				<KvItem term="Allocation">{eur(dryRun.result.allocated_cost_micro_eur)}{budget !== null ? ` of ${eur(budget)} unheld budget` : ''}</KvItem>
				{#if dryRun.result.fixed_tpp_targets.length > 0}<KvItem term="Fixed TPP targets"><pre class="text-xs">{JSON.stringify(dryRun.result.fixed_tpp_targets, null, 2)}</pre></KvItem>{/if}
			</Kv>
			<label class="mt-3 flex items-start gap-2"
				><input type="checkbox" bind:checked={confirmed} class="mt-1" />
				<span>Register this plan as an immutable draft. Registering spends nothing; every run is admitted separately against the ledger.</span></label
			>
			<Button size="sm" class="mt-2" disabled={!confirmed || create.pending} onclick={() => create.run()}>Register plan</Button>
		</div>
	{/if}
	{#if create.error}<Failure error={create.error} title="Plan was not registered" />{/if}
	{#if create.result}
		<p role="status" class="text-sm">Registered <Id id={create.result.id} href={resolve('/experiments/[id]', { id: create.result.id })} />.</p>
	{/if}
</Panel>
