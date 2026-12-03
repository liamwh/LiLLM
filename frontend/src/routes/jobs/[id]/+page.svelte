<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import * as api from '#lib/api/endpoints.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import CancelDialog from '#lib/components/studio/CancelDialog.svelte';
	import EventLog from '#lib/components/studio/EventLog.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { eur, label, utc } from '#lib/format.js';
	import { isTerminal } from '#lib/studio.svelte.js';
	import { RunTelemetry, describeStatus } from '#lib/telemetry/run-telemetry.svelte.js';

	const jobId = $derived(page.params.id ?? '');
	const job = remote(() => api.job(jobId), { intervalMs: 2000 });
	const cancel = action((reason: string) => api.cancelJob(jobId, reason), () => job.refresh());
	const stream = $derived(job.value?.kind === 'generate' ? 'samples' : 'metrics');

	let telemetry = $state.raw(new RunTelemetry());
	$effect(() => {
		const live = new RunTelemetry();
		telemetry = live;
		return live.connect({ jobId, stream, replay: 'full' });
	});

	const latestProgress = $derived(
		telemetry.raw.flatMap((event) => (event.type === 'job_progress' ? [event.payload] : [])).at(-1)
	);
	const json = (value: unknown) => JSON.stringify(value, null, 2);
</script>

<RemoteView remote={job} what="job">
	{#snippet children(current)}
		<PageHeader title={`Job ${current.id.slice(0, 8)}`} description={label(current.kind)}>
			{#snippet actions()}
				<StatusBadge status={current.status} />
				{#if !isTerminal(current.status) && !current.cancel_requested}<CancelDialog what="job" {cancel} />{/if}
			{/snippet}
		</PageHeader>
		{#if current.cancel_requested && !isTerminal(current.status)}
			<p role="status" class="text-warning text-sm">Cancellation requested; waiting for the worker to stop at a safe point.</p>
		{/if}

		<div class="grid gap-4 xl:grid-cols-2">
			<Panel title="Job">
				<Kv>
					<KvItem term="Job ID"><span class="font-mono text-xs">{current.id}</span></KvItem>
					<KvItem term="Operation">{label(current.kind)}</KvItem>
					<KvItem term="Run">{#if current.run_id}<Id id={current.run_id} href={resolve('/runs/[id]', { id: current.run_id })} />{:else}—{/if}</KvItem>
					<KvItem term="Attempt">{current.attempt}</KvItem>
					<KvItem term="Priority">{current.priority}</KvItem>
					<KvItem term="Cost cap">{current.max_cost_micro_eur == null ? 'none (ledger budget applies)' : eur(current.max_cost_micro_eur)}</KvItem>
					<KvItem term="Created">{current.created_at ? utc(current.created_at) : '—'}</KvItem>
					<KvItem term="Started">{current.started_at ? utc(current.started_at) : 'not started'}</KvItem>
					<KvItem term="Finished">{current.finished_at ? utc(current.finished_at) : '—'}</KvItem>
					<KvItem term="Last heartbeat">{current.heartbeat_at ? utc(current.heartbeat_at) : '—'}</KvItem>
				</Kv>
			</Panel>
			<Panel title="Progress and outcome">
				{#if latestProgress}
					<p class="text-sm">
						{label(latestProgress.phase)}{#if latestProgress.completed_units != null}: {latestProgress.completed_units}{latestProgress.total_units == null ? '' : ` of ${latestProgress.total_units}`}{/if}
						{#if latestProgress.message}<span class="text-muted-foreground"> · {latestProgress.message}</span>{/if}
					</p>
					{#if latestProgress.completed_units != null && latestProgress.total_units}
						<progress class="w-full" max={latestProgress.total_units} value={latestProgress.completed_units}
							>{latestProgress.completed_units} of {latestProgress.total_units}</progress
						>
					{/if}
				{/if}
				<details open={current.result_json != null}>
					<summary class="cursor-pointer text-sm font-medium">Result</summary>
					<pre class="bg-muted/40 mt-1 overflow-x-auto rounded p-2 text-xs">{current.result_json == null ? 'none yet' : json(current.result_json)}</pre>
				</details>
				{#if current.error_json != null}
					<div class="text-destructive text-sm">
						<p class="font-medium">Failure</p>
						<pre class="overflow-x-auto text-xs">{json(current.error_json)}</pre>
					</div>
				{/if}
				<details>
					<summary class="cursor-pointer text-sm font-medium">Progress record</summary>
					<pre class="bg-muted/40 mt-1 overflow-x-auto rounded p-2 text-xs">{json(current.progress_json)}</pre>
				</details>
			</Panel>
		</div>

		<p role="status" aria-live="polite" class="text-muted-foreground text-sm">Event stream ({stream}): {describeStatus(telemetry.status)}</p>
		<EventLog {telemetry} filename={`job-${jobId}-${stream}.jsonl`} />
	{/snippet}
</RemoteView>
