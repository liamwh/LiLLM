<script lang="ts">
	import { resolve } from '$app/paths';
	import * as api from '#lib/api/endpoints.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import Empty from '#lib/components/studio/Empty.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import LineChart from '#lib/components/studio/LineChart.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { age, bytes, count, eur, label, real, tariff, utc, watts } from '#lib/format.js';
	import { isTerminal, useStudio } from '#lib/studio.svelte.js';
	import { RunTelemetry, describeStatus } from '#lib/telemetry/run-telemetry.svelte.js';
	import { groupSeries, readings, trainLoss, validationSeries } from '#lib/telemetry/series.js';

	const studio = useStudio();
	const caps = $derived(studio.capabilities.value);
	const energy = $derived(studio.energy.value);
	const jobs = remote(() => api.jobs({ limit: 100 }), { intervalMs: 3000 });
	const runs = remote(() => api.runs({ limit: 100 }), { intervalMs: 4000 });

	const queue = $derived((jobs.value?.items ?? []).filter((job) => !isTerminal(job.status)));
	const activeRun = $derived((runs.value?.items ?? []).find((run) => run.status === 'running'));
	const activeRunId = $derived(activeRun?.id ?? null);

	let telemetry = $state.raw<RunTelemetry | null>(null);
	$effect(() => {
		if (!activeRunId) {
			telemetry = null;
			return;
		}
		const live = new RunTelemetry();
		telemetry = live;
		return live.connect({ runId: activeRunId, stream: 'metrics', replay: 'recent' });
	});
	const latest = $derived(telemetry?.steps.at(-1)?.payload);
</script>

<PageHeader
	title="Overview"
	description="Live state of the local control plane, worker queue, active training and electricity budget. Values come from the server; nothing here is estimated unless labelled."
/>

<div class="grid gap-4 lg:grid-cols-2 2xl:grid-cols-3">
	<Panel title="Control plane and worker">
		{#if caps}
			<Kv>
				<KvItem term="Server">{caps.health.server_ready ? 'ready' : 'not ready'}</KvItem>
				<KvItem term="Worker">
					<span class={caps.health.worker_ready ? 'text-success' : 'text-destructive'}>{caps.health.worker_ready ? 'online' : 'offline'}</span>
					{#if caps.health.latest_heartbeat_at}<span class="text-muted-foreground text-xs"> · heartbeat {age(caps.health.latest_heartbeat_at, studio.now)}</span>{/if}
				</KvItem>
				<KvItem term="CPU backend">{caps.cpu_backend ?? 'none advertised'}</KvItem>
				<KvItem term="CUDA backend">{caps.cuda_backend ?? 'none advertised'}</KvItem>
				<KvItem term="CPU operations">{caps.cpu_job_kinds.length ? caps.cpu_job_kinds.map(label).join(', ') : 'none'}</KvItem>
				<KvItem term="CUDA operations">{caps.cuda_job_kinds.length ? caps.cuda_job_kinds.map(label).join(', ') : 'none'}</KvItem>
				<KvItem term="Owner controls">{caps.owner_controls_enabled ? 'enabled on this server' : 'disabled (serve without --owner)'}</KvItem>
				<KvItem term="Limits"
					>{bytes(caps.max_body_bytes)} bodies · prompts ≤ {bytes(caps.max_generation_prompt_bytes)} · ≤ {caps.max_generation_tokens} new tokens</KvItem
				>
			</Kv>
			{#if !caps.health.worker_ready}
				<p class="text-warning text-sm">No worker heartbeat. Start <code class="font-mono">lillm worker --device cpu</code> against the same home.</p>
			{/if}
		{:else if studio.capabilities.error}
			<Failure error={studio.capabilities.error} title="Control plane unreachable" />
		{:else}
			<p class="text-muted-foreground text-sm">Loading…</p>
		{/if}
	</Panel>

	<Panel title="Electricity budget" description="Ledger totals (project cap EUR 15, planned EUR 12, locked reserve EUR 3)">
		{#if energy}
			<Kv>
				<KvItem term="Remaining (unheld)"><span class="font-mono tabular-nums">{eur(energy.budget_remaining_micro_eur)}</span></KvItem>
				<KvItem term="Charged"><span class="font-mono tabular-nums">{eur(energy.charged_micro_eur)}</span></KvItem>
				<KvItem term="Held by reservations"><span class="font-mono tabular-nums">{eur(energy.held_micro_eur)}</span></KvItem>
				<KvItem term="Planned / cap"><span class="font-mono tabular-nums">{eur(energy.planned_micro_eur)} / {eur(energy.cap_micro_eur)}</span></KvItem>
				<KvItem term="Locked reserve"><span class="font-mono tabular-nums">{eur(energy.locked_reserve_micro_eur)}</span></KvItem>
				<KvItem term="Pending reconciliation">{energy.pending_unreconciled}</KvItem>
				<KvItem term="Measurement">
					{#if energy.approval}
						{label(energy.approval.source_kind)} at {tariff(energy.approval.tariff_micro_eur_per_kwh)}{#if energy.approval.bound_watts_milli != null}, bound {watts(energy.approval.bound_watts_milli)}{/if}
						<span class="text-muted-foreground text-xs">· until {utc(energy.approval.valid_until)}</span>
					{:else}<span class="text-warning">no active approval</span>{/if}
				</KvItem>
				<KvItem term="Source health">{energy.source_healthy == null ? 'verified by the worker at admission (not reported here)' : energy.source_healthy ? 'healthy' : 'unhealthy'}</KvItem>
			</Kv>
			{#if energy.is_fixture}<p class="text-warning text-xs">This ledger is a test fixture, not household electricity.</p>{/if}
			<a class="text-sm underline-offset-2 hover:underline" href={resolve('/energy')}>Ledger and controls</a>
		{:else if studio.energy.error}
			<Failure error={studio.energy.error} title="Electricity ledger unavailable" />
		{:else}
			<p class="text-muted-foreground text-sm">Loading…</p>
		{/if}
	</Panel>

	<Panel title="Queue" description="Jobs not yet in a terminal state">
		{#if jobs.error && !jobs.value}<Failure error={jobs.error} />{/if}
		{#if queue.length === 0}
			<p class="text-muted-foreground text-sm">{jobs.value ? 'No queued or running job.' : 'Loading…'}</p>
		{:else}
			<ul class="divide-y text-sm">
				{#each queue as job (job.id)}
					<li class="flex flex-wrap items-center gap-2 py-1.5">
						<Id id={job.id} href={resolve('/jobs/[id]', { id: job.id })} />
						<span>{label(job.kind)}</span>
						<StatusBadge status={job.status} />
						<span class="text-muted-foreground ml-auto text-xs">{job.created_at ? age(job.created_at, studio.now) : ''}</span>
					</li>
				{/each}
			</ul>
		{/if}
		<a class="text-sm underline-offset-2 hover:underline" href={resolve('/jobs')}>All jobs</a>
	</Panel>
</div>

<Panel title="Active run">
	{#if !activeRun}
		<Empty title={runs.value ? 'No run is training' : 'Loading runs…'}>
			{#if runs.value}Recent runs are listed on <a class="underline" href={resolve('/runs')}>Runs</a>.{/if}
		</Empty>
	{:else}
		<div class="flex flex-wrap items-center gap-3 text-sm">
			<a class="font-medium underline-offset-2 hover:underline" href={resolve('/runs/[id]', { id: activeRun.id })}>Run {activeRun.id.slice(0, 8)}</a>
			<StatusBadge status={activeRun.status} />
			<span>{label(activeRun.stage)}</span>
			{#if telemetry}<span role="status" aria-live="polite" class="text-muted-foreground text-xs">{describeStatus(telemetry.status)}</span>{/if}
		</div>
		{#if latest}
			<Kv class="sm:grid-cols-[repeat(4,minmax(8rem,auto)_1fr)]">
				<KvItem term="Step"><span class="font-mono">{count(latest.optimizer_step)}</span></KvItem>
				<KvItem term="Tokens"><span class="font-mono">{count(latest.total_tokens)}</span></KvItem>
				<KvItem term="Train CE"><span class="font-mono">{real(latest.train_ce_nats)} nats</span></KvItem>
				<KvItem term="Throughput">{latest.tokens_per_s == null ? 'not reported' : `${real(latest.tokens_per_s)} tokens/s`}</KvItem>
				<KvItem term="Learning rate">{latest.lr.map((entry) => `${entry.group} ${real(entry.value, 3)}`).join(' · ') || '—'}</KvItem>
				<KvItem term="Peak VRAM">{latest.peak_vram_bytes == null ? 'not reported' : bytes(latest.peak_vram_bytes)}</KvItem>
				<KvItem term="Energy source">{latest.elapsed_energy_source ?? 'not reported'}</KvItem>
			</Kv>
		{/if}
		{#if telemetry}
			<div class="grid gap-4 xl:grid-cols-3">
				<LineChart
					title="Loss (recent window)"
					series={[...trainLoss(telemetry.steps, 'step'), ...validationSeries(telemetry.validations, 'step', (p) => p.ce_nats).map((s) => ({ ...s, name: `${s.name} CE` }))]}
					xName="optimizer step"
					yName="cross-entropy (nats/token)"
					group="overview"
					source="last ≤ 512 events of the run"
				/>
				<LineChart title="Learning rate" series={groupSeries(telemetry.steps, (p) => p.lr, 'step')} xName="optimizer step" yName="learning rate" group="overview" source="train_step.lr" />
				<LineChart
					title="Throughput"
					series={readings(telemetry.steps, 'step', [{ name: 'tokens/s', read: (p) => p.tokens_per_s }])}
					xName="optimizer step"
					yName="tokens per second"
					group="overview"
					source="train_step.tokens_per_s"
				/>
			</div>
		{/if}
	{/if}
</Panel>
