<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import * as api from '#lib/api/endpoints.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import CancelDialog from '#lib/components/studio/CancelDialog.svelte';
	import EventLog from '#lib/components/studio/EventLog.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import GateNote from '#lib/components/studio/GateNote.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import LineChart from '#lib/components/studio/LineChart.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import StatusBadge from '#lib/components/studio/StatusBadge.svelte';
	import { bytes, count, label, millis, real, utc } from '#lib/format.js';
	import { isJsonObject } from '#lib/json.js';
	import { cpuGate, isTerminal, newIdempotencyKey, useStudio } from '#lib/studio.svelte.js';
	import { RunTelemetry, describeStatus } from '#lib/telemetry/run-telemetry.svelte.js';
	import { axisName, groupSeries, readings, trainLoss, validationSeries, type Axis } from '#lib/telemetry/series.js';
	import type { Series } from '#lib/components/studio/LineChart.svelte';

	const studio = useStudio();
	const runId = $derived(page.params.id ?? '');
	const run = remote(() => api.run(runId), { intervalMs: 4000 });
	const checkpoints = remote(() => api.checkpoints({ limit: 500 }), { intervalMs: 10000 });
	const exports = remote(() => api.exportsList({ limit: 200 }), { intervalMs: 5000 });
	const goodput = remote(() => api.goodput(runId));

	let telemetry = $state.raw(new RunTelemetry());
	$effect(() => {
		const live = new RunTelemetry();
		telemetry = live;
		return live.connect({ runId, stream: 'metrics', replay: 'full' });
	});

	let axis = $state<Axis>('step');
	let smoothing = $state(0);

	const smooth = (series: readonly Series[], alpha: number): Series[] =>
		series.map((entry) => {
			let state: number | null = null;
			return {
				name: `${entry.name} (EMA α=${alpha})`,
				points: entry.points.map(([x, y]) => {
					if (y === null) return [x, null] as const;
					state = state === null ? y : alpha * state + (1 - alpha) * y;
					return [x, state] as const;
				})
			};
		});

	const loss = $derived.by(() => {
		const train = trainLoss(telemetry.steps, axis);
		const validation = validationSeries(telemetry.validations, axis, (payload) => payload.ce_nats).map((entry) => ({
			...entry,
			name: `${entry.name} CE`
		}));
		return [...train, ...(smoothing > 0 ? smooth(train, smoothing) : []), ...validation];
	});
	const bpb = $derived(validationSeries(telemetry.validations, axis, (payload) => payload.bpb));
	const lr = $derived(groupSeries(telemetry.steps, (payload) => payload.lr, axis));
	const wd = $derived(groupSeries(telemetry.steps, (payload) => payload.weight_decay, axis));
	const norms = $derived(
		readings(telemetry.steps, axis, [
			{ name: 'grad norm before clip', read: (p) => p.grad_norm_before_clip },
			{ name: 'grad norm after clip', read: (p) => p.grad_norm_after_clip },
			{ name: 'update norm', read: (p) => p.update_norm }
		])
	);
	const paramNorm = $derived(readings(telemetry.steps, axis, [{ name: 'parameter norm', read: (p) => p.param_norm }]));
	const throughput = $derived(readings(telemetry.steps, axis, [{ name: 'tokens/s', read: (p) => p.tokens_per_s }]));
	const timing = $derived(
		readings(telemetry.steps, axis, [
			{ name: 'step wall', read: (p) => p.step_wall_ms },
			{ name: 'compute', read: (p) => p.compute_ms },
			{ name: 'optimizer', read: (p) => p.optimizer_ms },
			{ name: 'data', read: (p) => p.data_ms }
		])
	);
	const energySeries = $derived(
		readings(telemetry.steps, axis, [
			{ name: 'wall energy (J)', read: (p) => p.wall_joules },
			{ name: 'GPU energy (J)', read: (p) => p.gpu_joules }
		])
	);
	const energyReported = $derived(energySeries.some((s) => s.points.some(([, y]) => y !== null)));
	const vram = $derived(
		readings(telemetry.steps, axis, [
			{ name: 'peak VRAM (MiB)', read: (p) => (p.peak_vram_bytes == null ? null : p.peak_vram_bytes / 1048576) }
		])
	);
	const vramReported = $derived(vram.some((s) => s.points.some(([, y]) => y !== null)));
	const latest = $derived(telemetry.steps.at(-1)?.payload);
	const group = $derived(`run-${runId}`);

	const runCheckpoints = $derived(
		(checkpoints.value?.items ?? [])
			.filter((checkpoint) => checkpoint.run_id === runId)
			.sort((a, b) => a.optimizer_step - b.optimizer_step || a.created_at.localeCompare(b.created_at))
	);
	const runExports = $derived(
		(exports.value?.items ?? []).filter((item) => item.kind === 'metrics' && item.source_run_ids.includes(runId))
	);

	const cancel = action((reason: string) => api.cancelRun(runId, reason), () => run.refresh());

	let exportKey = $state(newIdempotencyKey('metrics'));
	let exportId = $state(crypto.randomUUID());
	const metricsGate = $derived(cpuGate(studio.capabilities.value, 'export_metrics'));
	const exportMetrics = action(
		(_: void) =>
			api.submitJob({ kind: 'export_metrics', export_id: exportId, run_ids: [runId], requires_cuda: false }, exportKey),
		() => exports.refresh()
	);
	const newExport = () => {
		exportKey = newIdempotencyKey('metrics');
		exportId = crypto.randomUUID();
		exportMetrics.reset();
	};

	const summaryFact = (value: unknown, key: string) =>
		isJsonObject(value) && typeof value[key] === 'string' ? String(value[key]) : null;

</script>

<RemoteView remote={run} what="run">
	{#snippet children(current)}
		<PageHeader
			title={`Run ${current.id.slice(0, 8)}`}
			description={`${label(current.kind)} · stage ${current.stage} · seed ${current.seed}`}
		>
			{#snippet actions()}
				<StatusBadge status={current.status} />
				{#if !isTerminal(current.status) && current.status !== 'cancel_requested'}
					<CancelDialog what="run" {cancel} />
				{/if}
			{/snippet}
		</PageHeader>

		<div class="grid gap-4 xl:grid-cols-3">
			<Panel title="Run" class="xl:col-span-2">
				<Kv>
					<KvItem term="Run ID"><span class="font-mono text-xs">{current.id}</span></KvItem>
					<KvItem term="Dataset"><Id id={current.dataset_id} href={resolve('/datasets/[id]', { id: current.dataset_id })} /></KvItem>
					<KvItem term="Tokenizer"
						><Id id={current.tokenizer_id} href={resolve('/tokenizers/[id]', { id: current.tokenizer_id })} /></KvItem
					>
					<KvItem term="Config digest"><span class="font-mono text-xs break-all">{current.config_digest}</span></KvItem>
					{#if current.experiment_id}<KvItem term="Experiment"
							><Id id={current.experiment_id} href={resolve('/experiments/[id]', { id: current.experiment_id })} /></KvItem
						>{/if}
					{#if current.parent_run_id}<KvItem term="Parent run"
							><Id id={current.parent_run_id} href={resolve('/runs/[id]', { id: current.parent_run_id })} /></KvItem
						>{/if}
					<KvItem term="Attempts">{current.attempt_count}</KvItem>
					<KvItem term="Created">{utc(current.created_at)}</KvItem>
					<KvItem term="Started">{current.started_at ? utc(current.started_at) : 'not started'}</KvItem>
					<KvItem term="Finished">{current.finished_at ? utc(current.finished_at) : '—'}</KvItem>
					{#if summaryFact(current.summary_json, 'stop_reason')}<KvItem term="Stop reason"
							>{label(summaryFact(current.summary_json, 'stop_reason') ?? '')}</KvItem
						>{/if}
					{#if current.failure_json}<KvItem term="Failure"
							><span class="text-destructive">{summaryFact(current.failure_json, 'message') ?? 'reported'}</span></KvItem
						>{/if}
				</Kv>
				{#if cancel.result}<p role="status" class="text-sm">Cancellation requested; the worker stops at its next safe point.</p>{/if}
			</Panel>

			<Panel title="Latest step" description="Most recent train_step event of this run">
				{#if latest}
					<Kv>
						<KvItem term="Optimizer step"><span class="font-mono tabular-nums">{count(latest.optimizer_step)}</span></KvItem>
						<KvItem term="Valid tokens (total)"><span class="font-mono tabular-nums">{count(latest.total_tokens)}</span></KvItem>
						<KvItem term="Train CE"><span class="font-mono tabular-nums">{real(latest.train_ce_nats)} nats</span></KvItem>
						<KvItem term="Throughput"
							>{latest.tokens_per_s == null ? 'not reported' : `${real(latest.tokens_per_s)} tokens/s`}</KvItem
						>
						<KvItem term="Step wall time">{latest.step_wall_ms == null ? 'not reported' : millis(latest.step_wall_ms)}</KvItem>
						<KvItem term="Energy source">{latest.elapsed_energy_source ?? 'not reported'}</KvItem>
						{#if latest.loop_count != null}<KvItem term="Loop count">{latest.loop_count}</KvItem>{/if}
					</Kv>
				{:else}
					<p class="text-muted-foreground text-sm">No training step recorded yet.</p>
				{/if}
			</Panel>
		</div>

		<section aria-label="Telemetry" class="flex flex-col gap-4">
			<div class="flex flex-wrap items-center justify-between gap-3 rounded-lg border px-3 py-2 text-sm">
				<p role="status" aria-live="polite" class="flex flex-wrap items-center gap-x-3">
					<span
						class={[
							'size-2 rounded-full',
							telemetry.status.state === 'live'
								? 'bg-success'
								: telemetry.status.state === 'failed'
									? 'bg-destructive'
									: 'bg-warning'
						]}
						aria-hidden="true"
					></span>
					<span>Event stream: {describeStatus(telemetry.status)}</span>
					<span class="text-muted-foreground">{count(telemetry.received)} events received</span>
					{#if telemetry.invalid.length + telemetry.decodeErrors.length > 0}
						<span class="text-destructive">
							{telemetry.invalid.length + telemetry.decodeErrors.length} events did not match the contract (listed in the event log)
						</span>
					{/if}
				</p>
				<div class="flex flex-wrap items-center gap-3">
					<fieldset class="flex items-center gap-2">
						<legend class="sr-only">Horizontal axis</legend>
						<span class="text-muted-foreground text-xs" aria-hidden="true">x axis</span>
						{#each ['step', 'tokens', 'elapsed'] as const as option (option)}
							<label class="flex items-center gap-1 text-xs">
								<input type="radio" name="axis" value={option} bind:group={axis} />
								{axisName[option]}
							</label>
						{/each}
					</fieldset>
					<label class="flex items-center gap-1 text-xs">
						Smoothing
						<select bind:value={smoothing} class="bg-background rounded border px-1 py-0.5 text-xs">
							<option value={0}>off (raw only)</option>
							<option value={0.6}>EMA α = 0.6</option>
							<option value={0.9}>EMA α = 0.9</option>
						</select>
					</label>
				</div>
			</div>

			<div class="grid gap-4 xl:grid-cols-2">
				<Panel title="Loss">
					<LineChart
						title="Cross-entropy"
						series={loss}
						xName={axisName[axis]}
						yName="cross-entropy (nats/token)"
						{group}
						source={smoothing > 0
							? 'train_step and validation events; the EMA series is a display transform, raw series shown alongside'
							: 'train_step and validation events'}
					/>
				</Panel>
				<Panel title="Validation bits per byte">
					<LineChart title="Validation BPB" series={bpb} xName={axisName[axis]} yName="bits per raw byte" {group} source="validation events" />
				</Panel>
				<Panel title="Learning rate by optimiser group">
					<LineChart title="Learning rate" series={lr} xName={axisName[axis]} yName="learning rate" {group} source="train_step.lr" />
				</Panel>
				<Panel title="Weight decay by optimiser group">
					<LineChart title="Weight decay" series={wd} xName={axisName[axis]} yName="weight decay" {group} source="train_step.weight_decay" />
				</Panel>
				<Panel title="Gradient and update norms">
					<LineChart title="Norms" series={norms} xName={axisName[axis]} yName="L2 norm" yLog {group} source="train_step (log scale)" />
				</Panel>
				<Panel title="Parameter norm">
					<LineChart title="Parameter norm" series={paramNorm} xName={axisName[axis]} yName="L2 norm" {group} source="train_step.param_norm" />
				</Panel>
				<Panel title="Throughput">
					<LineChart title="Throughput" series={throughput} xName={axisName[axis]} yName="tokens per second" {group} source="train_step.tokens_per_s (measured by the worker)" />
				</Panel>
				<Panel title="Step timing">
					<LineChart title="Step timing" series={timing} xName={axisName[axis]} yName="duration (ms)" {group} source="train_step timings" />
				</Panel>
				<Panel title="Energy and memory">
					{#if energyReported}
						<LineChart title="Energy per step" series={energySeries} xName={axisName[axis]} yName="energy (J)" {group} source="train_step wall_joules / gpu_joules" />
					{:else}
						<p class="text-muted-foreground text-sm">
							No per-step energy readings were recorded for this run. The run's electricity charges are on the Energy page
							ledger, labelled with their source.
						</p>
					{/if}
					{#if vramReported}
						<LineChart title="Peak VRAM" series={vram} xName={axisName[axis]} yName="peak VRAM (MiB)" {group} source="train_step.peak_vram_bytes" />
					{:else}
						<p class="text-muted-foreground text-sm">No VRAM readings: this run did not report device memory (CPU runs have none).</p>
					{/if}
				</Panel>
				{#if telemetry.stress.length > 0}
					<Panel title="Stability stress">
						<LineChart
							title="Stress loss"
							series={[
								{ name: 'loss', points: telemetry.stress.map((e) => [e.payload.attempted_step, e.payload.loss_nats ?? null] as const) },
								{ name: 'rolling median', points: telemetry.stress.map((e) => [e.payload.attempted_step, e.payload.loss_median_nats ?? null] as const) }
							]}
							xName="attempted step"
							yName="loss (nats)"
							source="stress events"
						/>
						<p class="text-xs">
							{telemetry.stress.at(-1)?.payload.loss_spikes ?? 0} loss spikes recorded; last status {telemetry.stress.at(-1)?.payload.status}
						</p>
					</Panel>
				{/if}
				{#if telemetry.recurrence.length > 0}
					{@const last = telemetry.recurrence.at(-1)}
					<Panel title="Recurrent state convergence" description="Latest recurrence_diagnostics event">
						{#if last}
							<LineChart
								title={`Relative state change at step ${last.payload.optimizer_step}`}
								series={[
									{ name: '‖hₜ − hₜ₋₁‖ / ‖hₜ₋₁‖', points: last.payload.iterations.map((i) => [i.iteration, i.rel_l2_delta] as const) },
									{ name: 'cosine(hₜ, hₜ₋₁)', points: last.payload.iterations.map((i) => [i.iteration, i.cosine] as const) }
								]}
								xName="loop iteration"
								yName="ratio (dimensionless)"
								source="recurrence_diagnostics"
							/>
						{/if}
					</Panel>
				{/if}
			</div>
		</section>

		<div class="grid gap-4 xl:grid-cols-2">
			<Panel title="Checkpoint timeline" description="Registry checkpoints for this run, by optimizer step">
				<RemoteView remote={checkpoints} what="checkpoints">
					{#snippet children()}
						{#if runCheckpoints.length === 0}
							<p class="text-muted-foreground text-sm">No checkpoint registered yet.</p>
						{:else}
							<ol class="divide-y text-sm">
								{#each runCheckpoints as checkpoint (checkpoint.id)}
									<li class="flex flex-wrap items-center gap-x-3 gap-y-1 py-1.5">
										<span class="w-16 font-mono text-xs tabular-nums">step {checkpoint.optimizer_step}</span>
										<span class="rounded border px-1.5 text-xs">{checkpoint.kind}</span>
										<span class="text-muted-foreground text-xs">{bytes(checkpoint.bytes)}</span>
										<span class={['text-xs', checkpoint.verified ? 'text-success' : 'text-warning']}
											>{checkpoint.verified ? 'verified' : 'unverified'}</span
										>
										<a class="ml-auto text-xs underline-offset-2 hover:underline" href={`${resolve('/checkpoints')}?checkpoint=${checkpoint.id}`}
											>Inspect / export</a
										>
									</li>
								{/each}
							</ol>
						{/if}
					{/snippet}
				</RemoteView>
			</Panel>

			<Panel title="Metrics export" description="Worker-built Parquet snapshot with its captured watermark">
				<div class="flex flex-wrap items-center gap-2">
					<Button
						size="sm"
						disabled={!metricsGate.allowed || exportMetrics.pending || exportMetrics.result !== undefined}
						aria-describedby="metrics-gate"
						onclick={() => exportMetrics.run()}>{exportMetrics.pending ? 'Submitting…' : 'Export this run as Parquet'}</Button
					>
					{#if exportMetrics.result}
						<span class="text-sm">
							Submitted job <Id id={exportMetrics.result.id} href={resolve('/jobs/[id]', { id: exportMetrics.result.id })} />
							({label(exportMetrics.result.status)}).</span
						>
						<Button size="sm" variant="outline" onclick={newExport}>New export</Button>
					{/if}
				</div>
				<GateNote gate={metricsGate} id="metrics-gate" />
				{#if exportMetrics.error}<Failure error={exportMetrics.error} title="Export was not admitted" />{/if}
				{#if runExports.length > 0}
					<ul class="divide-y text-sm">
						{#each runExports as item (item.id)}
							<li class="flex flex-wrap items-center gap-2 py-1.5">
								<Id id={item.id} />
								<StatusBadge status={item.status} />
								<span class="text-muted-foreground text-xs">{item.file_bytes == null ? '' : bytes(item.file_bytes)}</span>
								{#if item.status === 'validated'}
									<a class="ml-auto text-xs underline" href={api.exportDownloadUrl(item.id)} download>Download metrics.parquet</a>
								{:else if item.reason}
									<span class="text-destructive text-xs">{item.reason}</span>
								{/if}
							</li>
						{/each}
					</ul>
				{:else}
					<p class="text-muted-foreground text-sm">No metrics export of this run yet.</p>
				{/if}
				<p class="text-muted-foreground text-xs">
					The event log below can also be saved as JSONL exactly as received from the server.
				</p>
			</Panel>

			<Panel title="Goodput" description="Run-wide active time from supervisor records (goodput endpoint)">
				{#if goodput.value}
					<Kv>
						<KvItem term="Reservations">{goodput.value.reservations} ({goodput.value.timed_reservations} with timing)</KvItem>
						<KvItem term="Known active time">{millis(Math.round(goodput.value.known_active_ns / 1e6))}</KvItem>
						<KvItem term="Full active window">{goodput.value.active_ns == null ? 'incomplete' : millis(Math.round(goodput.value.active_ns / 1e6))}</KvItem>
						<KvItem term="Valid tokens">{goodput.value.valid_tokens == null ? '—' : count(goodput.value.valid_tokens)}</KvItem>
						<KvItem term="Estimated model FLOPs"
							>{goodput.value.estimated_model_flops == null ? '—' : real(goodput.value.estimated_model_flops)} (estimate)</KvItem
						>
					</Kv>
				{:else if goodput.error}
					<Failure error={goodput.error} title="Goodput unavailable" />
				{:else}
					<p class="text-muted-foreground text-sm">Loading…</p>
				{/if}
			</Panel>
		</div>

		<EventLog {telemetry} filename={`run-${runId}-metrics.jsonl`} />
	{/snippet}
</RemoteView>
