<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { goto } from '$app/navigation';
	import { Effect } from 'effect';
	import type { Format, Quantisation } from '#lib/api/contract.js';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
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
	import { bytes, label, real, utc } from '#lib/format.js';
	import { isJsonObject } from '#lib/json.js';
	import { JobSubmission } from '#lib/jobs.svelte.js';
	import { cpuGate, useStudio } from '#lib/studio.svelte.js';

	const studio = useStudio();
	const checkpoints = remote(() => api.checkpoints({ limit: 500 }), { intervalMs: 8000 });
	const exports = remote(() => api.exportsList({ limit: 200 }), { intervalMs: 4000 });
	const selectedId = $derived(page.url.searchParams.get('checkpoint'));
	const selected = $derived((checkpoints.value?.items ?? []).find((item) => item.id === selectedId) ?? null);

	/** Kinds the server accepts as resume sources; others hold weights for export or evaluation only. */
	const resumable = (kind: string) => ['initial', 'periodic', 'best', 'final'].includes(kind);

	const latestCe = (metrics: unknown) => {
		if (!isJsonObject(metrics)) return null;
		const step = metrics.latest_train_step;
		return isJsonObject(step) && typeof step.train_ce_nats === 'number' ? step.train_ce_nats : null;
	};

	// Capability matrix: one preflight per export target for the selected checkpoint.
	let loops = $state('');
	const loopCount = $derived(loops.trim() === '' ? null : Number(loops));
	const loopsValid = $derived(loopCount === null || (Number.isInteger(loopCount) && loopCount >= 1 && loopCount <= 64));
	const targets: ReadonlyArray<{ key: string; format: Format; quantisation: Quantisation | null; title: string; note: string }> = [
		{ key: 'safetensors', format: 'safe_tensors', quantisation: null, title: 'SafeTensors (FP32)', note: 'Canonical bundle; native LiLLM runtime.' },
		{ key: 'onnx', format: 'onnx', quantisation: null, title: 'ONNX (FP32)', note: 'Validated in ONNX Runtime; Loop models need a fixed loop count.' },
		{ key: 'gguf', format: 'gguf', quantisation: 'none', title: 'GGUF (FP32)', note: 'Qwen-compatible profile only; validated with llama.cpp.' },
		{ key: 'gguf-q8', format: 'gguf', quantisation: 'q8_0', title: 'GGUF Q8_0', note: 'Quantised GGUF when the shape allows it.' },
		{ key: 'gguf-q4', format: 'gguf', quantisation: 'q4_k_m', title: 'GGUF Q4_K_M', note: 'Quantised GGUF when the shape allows it.' }
	];
	const preflight = remote(() =>
		selected && loopsValid
			? Effect.forEach(
					targets,
					(target) =>
						api
							.exportPreflight({
								checkpoint_id: selected.id,
								format: target.format,
								dtype: 'f32',
								loops: target.format === 'onnx' ? loopCount : null,
								gguf_quantisation: target.quantisation
							})
							.pipe(Effect.map((check) => ({ key: target.key, check }))),
					{ concurrency: 2 }
				)
			: null
	);
	const checkFor = (key: string) => preflight.value?.find((entry) => entry.key === key)?.check;

	const exportGate = $derived(cpuGate(studio.capabilities.value, 'export_model'));
	const quantiseGate = $derived(cpuGate(studio.capabilities.value, 'quantise'));
	const submissions = new Map(targets.map((target) => [target.key, new JobSubmission(`export-${target.key}`, 'jobs', () => exports.refresh())]));
	const quantise = new JobSubmission('quantise', 'jobs', () => exports.refresh());
	let bits = $state<8 | 4>(8);

	const exportEnvelope = (target: (typeof targets)[number]) =>
		selected
			? {
					kind: 'export_model' as const,
					export_id: crypto.randomUUID(),
					checkpoint_id: selected.id,
					format: target.format,
					dtype: 'f32' as const,
					loops: target.format === 'onnx' ? loopCount : null,
					gguf_quantisation: target.quantisation,
					requires_cuda: false
				}
			: new InputError({ field: 'Checkpoint', message: 'Select a checkpoint.' });

	const select = (id: string) => goto(`${resolve('/checkpoints')}?checkpoint=${id}`, { replace: true, shallow: true });
	const sourceExports = $derived((exports.value?.items ?? []).filter((item) => !selected || item.source_checkpoint_id === selected.id));
	const json = (value: unknown) => JSON.stringify(value, null, 2);
</script>

<PageHeader
	title="Checkpoints & exports"
	description="Verified checkpoints, their lineage, and capability-aware exports. Export eligibility comes from the server's preflight for the exact checkpoint; downloads are offered only for validated, published files."
/>

<div class="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
	<Panel title="Checkpoints">
		<RemoteView remote={checkpoints} what="checkpoints">
			{#snippet children(list)}
				{#if list.items.length === 0}
					<Empty title="No checkpoint yet">Checkpoints appear when a training run saves one.</Empty>
				{:else}
					<div class="max-h-[36rem] overflow-auto rounded-md border">
						<table class="w-full text-sm">
							<caption class="sr-only">Checkpoints; choose one to inspect and export</caption>
							<thead class="bg-muted/60 text-muted-foreground sticky top-0 text-left text-xs">
								<tr>
									<th scope="col" class="px-2 py-1.5 font-medium">Checkpoint</th>
									<th scope="col" class="px-2 py-1.5 font-medium">Run</th>
									<th scope="col" class="px-2 py-1.5 text-right font-medium">Step</th>
									<th scope="col" class="px-2 py-1.5 font-medium">Kind</th>
									<th scope="col" class="px-2 py-1.5 text-right font-medium">Size</th>
									<th scope="col" class="px-2 py-1.5 font-medium">Integrity</th>
								</tr>
							</thead>
							<tbody>
								{#each list.items as checkpoint (checkpoint.id)}
									<tr class={['border-t', checkpoint.id === selectedId ? 'bg-accent' : 'hover:bg-muted/30']}>
										<td class="px-2 py-1">
											<button
												class="font-mono text-xs underline-offset-2 hover:underline"
												aria-pressed={checkpoint.id === selectedId}
												onclick={() => select(checkpoint.id)}>{checkpoint.id.slice(0, 8)}</button
											>
										</td>
										<td class="px-2 py-1"><Id id={checkpoint.run_id} href={resolve('/runs/[id]', { id: checkpoint.run_id })} /></td>
										<td class="px-2 py-1 text-right tabular-nums">{checkpoint.optimizer_step}</td>
										<td class="px-2 py-1 text-xs">{checkpoint.kind} <span class="text-muted-foreground">· {resumable(checkpoint.kind) ? 'resumable' : 'weights only'}</span></td>
										<td class="px-2 py-1 text-right text-xs">{bytes(checkpoint.bytes)}</td>
										<td class={['px-2 py-1 text-xs', checkpoint.verified ? 'text-success' : 'text-warning']}>{checkpoint.verified ? 'verified' : 'unverified'}</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{/if}
			{/snippet}
		</RemoteView>
	</Panel>

	<div class="flex min-w-0 flex-col gap-4">
		{#if !selected}
			<Panel title="Export"><Empty title="Choose a checkpoint">Its export capability matrix and actions appear here.</Empty></Panel>
		{:else}
			<Panel title={`Checkpoint ${selected.id.slice(0, 8)}`} description="Source identity for every export below">
				<Kv>
					<KvItem term="Checkpoint ID"><span class="font-mono text-xs">{selected.id}</span></KvItem>
					<KvItem term="Run"><Id id={selected.run_id} href={resolve('/runs/[id]', { id: selected.run_id })} /></KvItem>
					<KvItem term="Kind">{selected.kind} ({resumable(selected.kind) ? 'resumable training state' : 'weights only'})</KvItem>
					<KvItem term="Optimizer step">{selected.optimizer_step}</KvItem>
					<KvItem term="Size / precision">{bytes(selected.bytes)} · FP32 training state</KvItem>
					<KvItem term="Integrity">{selected.verified ? 'verified' : 'not verified: exports are refused'}</KvItem>
					<KvItem term="Parent">{#if selected.parent_checkpoint_id}<Id id={selected.parent_checkpoint_id} />{:else}none (initial lineage){/if}</KvItem>
					<KvItem term="Train CE at save">{latestCe(selected.metrics_json) == null ? '—' : `${real(latestCe(selected.metrics_json) ?? 0)} nats`}</KvItem>
					<KvItem term="Saved">{utc(selected.created_at)}</KvItem>
				</Kv>
			</Panel>

			<Panel title="Export capability matrix" description="POST /exports/preflight for each target; reasons are the server's">
				{#snippet actions()}
					<label class="flex items-center gap-1 text-xs"
						>ONNX loop count
						<input bind:value={loops} inputmode="numeric" placeholder="dense: empty" aria-invalid={!loopsValid} class="bg-background w-24 rounded border px-1 py-0.5" />
					</label>
				{/snippet}
				{#if !loopsValid}<p class="text-warning text-xs">Loop count must be a whole number from 1 to 64, or empty for dense models.</p>{/if}
				{#if preflight.error}<Failure error={preflight.error} title="Preflight failed" />{/if}
				<ul class="divide-y">
					{#each targets as target (target.key)}
						{@const check = checkFor(target.key)}
						{@const submission = submissions.get(target.key)}
						<li class="flex flex-col gap-1 py-2 text-sm">
							<div class="flex flex-wrap items-center gap-2">
								<span class="font-medium">{target.title}</span>
								{#if check === undefined}
									<span class="text-muted-foreground text-xs">{preflight.loading ? 'checking…' : '—'}</span>
								{:else if check.configuration_eligible}
									<span class="text-success text-xs">eligible</span>
								{:else}
									<span class="text-warning text-xs">unavailable</span>
								{/if}
								{#if check?.runtime_available != null}
									<span class="text-muted-foreground text-xs">· validation runtime {check.runtime_available ? 'available' : 'unavailable'}</span>
								{/if}
								{#if submission}
									<Button
										size="xs"
										class="ml-auto"
										disabled={!check?.configuration_eligible || !exportGate.allowed || submission.action.pending || submission.action.result !== undefined}
										onclick={() => submission.action.run(exportEnvelope(target))}>Export</Button
									>
								{/if}
							</div>
							<p class="text-muted-foreground text-xs">{check && !check.configuration_eligible && check.reason ? check.reason : target.note}</p>
							{#if submission}<SubmissionResult {submission} />{/if}
						</li>
					{/each}
				</ul>
				<GateNote gate={exportGate} />
			</Panel>

			<Panel title="Native quantisation" description="Symmetric INT8 or packed INT4 SafeTensors, scored against FP32 by the worker">
				<form
					class="flex flex-wrap items-end gap-3 text-sm"
					onsubmit={(event) => {
						event.preventDefault();
						quantise.action.run({
							kind: 'quantise',
							export_id: crypto.randomUUID(),
							checkpoint_id: selected.id,
							bits,
							scheme: bits === 8 ? 'symmetric_int8' : 'symmetric_int4',
							requires_cuda: false
						});
					}}
				>
					<fieldset class="flex gap-3">
						<legend class="sr-only">Bit width</legend>
						<label class="flex items-center gap-1"><input type="radio" bind:group={bits} value={8} /> INT8</label>
						<label class="flex items-center gap-1"><input type="radio" bind:group={bits} value={4} /> INT4</label>
					</fieldset>
					<Button type="submit" size="sm" disabled={!selected.verified || !quantiseGate.allowed || quantise.action.pending || quantise.action.result !== undefined}>Quantise</Button>
				</form>
				<GateNote gate={quantiseGate} />
				<SubmissionResult submission={quantise} />
			</Panel>
		{/if}
	</div>
</div>

<Panel title={selected ? `Exports of checkpoint ${selected.id.slice(0, 8)}` : 'All exports'} description="Status, validation report and runtime versions as recorded by the worker">
	<RemoteView remote={exports} what="exports">
		{#snippet children()}
			{#if sourceExports.length === 0}
				<p class="text-muted-foreground text-sm">No exports{selected ? ' of this checkpoint' : ''} yet.</p>
			{:else}
				<ul class="divide-y">
					{#each sourceExports as item (item.id)}
						<li class="flex flex-col gap-1 py-2 text-sm">
							<div class="flex flex-wrap items-center gap-2">
								<Id id={item.id} />
								<span class="font-medium">{label(item.format)}</span>
								<span class="text-muted-foreground text-xs">{item.kind}</span>
								<StatusBadge status={item.status} />
								{#if item.file_bytes != null}<span class="text-muted-foreground text-xs">{bytes(item.file_bytes)}</span>{/if}
								{#if item.status === 'validated'}
									<a class="ml-auto text-xs underline" href={api.exportDownloadUrl(item.id)} download>Download</a>
								{:else}
									<span class="text-muted-foreground ml-auto text-xs">download available after validation</span>
								{/if}
							</div>
							{#if item.reason}<p class="text-destructive text-xs">{item.reason}</p>{/if}
							<details class="text-xs">
								<summary class="text-muted-foreground cursor-pointer">Validation report and runtime versions</summary>
								<div class="grid gap-2 md:grid-cols-2">
									<pre class="bg-muted/40 overflow-x-auto rounded p-2">{item.validation_json == null ? 'not validated' : json(item.validation_json)}</pre>
									<pre class="bg-muted/40 overflow-x-auto rounded p-2">{json(item.runtime_versions_json)}</pre>
								</div>
								<pre class="bg-muted/40 mt-2 overflow-x-auto rounded p-2">{json(item.request_json)}</pre>
							</details>
						</li>
					{/each}
				</ul>
			{/if}
		{/snippet}
	</RemoteView>
</Panel>
