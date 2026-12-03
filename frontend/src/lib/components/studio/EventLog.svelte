<!--
	Recorded events of one stream, newest first, with a kind filter, raw payloads and a
	JSONL download of exactly what the server sent. Malformed events stay visible.
-->
<script lang="ts">
	import { Button } from '#lib/components/ui/button/index.js';
	import type { RunTelemetry } from '#lib/telemetry/run-telemetry.svelte.js';
	import { bytes, label, millis, real } from '#lib/format.js';
	import Empty from './Empty.svelte';
	import Panel from './Panel.svelte';

	let { telemetry, filename }: { telemetry: RunTelemetry; filename: string } = $props();

	let kindFilter = $state('all');
	const kinds = $derived([...new Set(telemetry.raw.map((event) => event.envelope.kind))].sort());
	const visible = $derived(
		telemetry.raw.filter((event) => kindFilter === 'all' || event.envelope.kind === kindFilter).slice(-200).reverse()
	);

	const download = () => {
		const text = telemetry.raw.map((event) => JSON.stringify(event.envelope)).join('\n') + '\n';
		const href = URL.createObjectURL(new Blob([text], { type: 'application/x-ndjson' }));
		const link = document.createElement('a');
		link.href = href;
		link.download = filename;
		link.click();
		URL.revokeObjectURL(href);
	};

	const summary = (event: (typeof telemetry.raw)[number]): string => {
		switch (event.type) {
			case 'train_step':
				return `step ${event.payload.optimizer_step} · CE ${real(event.payload.train_ce_nats)} nats`;
			case 'validation':
				return `${event.payload.split} · step ${event.payload.optimizer_step} · CE ${real(event.payload.ce_nats)} nats${event.payload.bpb == null ? '' : ` · ${real(event.payload.bpb)} bits/byte`}`;
			case 'checkpoint':
				return `${event.payload.kind} checkpoint · step ${event.payload.optimizer_step} · ${bytes(event.payload.bytes)}`;
			case 'lifecycle':
				return `${label(event.payload.phase)}${event.payload.message ? ` · ${event.payload.message}` : ''}`;
			case 'job_progress':
				return `${label(event.payload.phase)}${event.payload.completed_units == null ? '' : ` · ${event.payload.completed_units}${event.payload.total_units == null ? '' : ` / ${event.payload.total_units}`}`}`;
			case 'sample':
				return `${event.payload.event}${event.payload.event === 'token' ? ` · ${JSON.stringify(event.payload.text)}` : ''}`;
			case 'inspect':
				return `${event.payload.kind}${event.payload.logical_layer ? ` · layer ${event.payload.logical_layer}` : ''}`;
			case 'failure':
				return event.payload.message;
			case 'invalid':
				return `does not match its kind: ${event.error.slice(0, 160)}`;
			default:
				return '';
		}
	};
</script>

<Panel title="Event log" description="Most recent 200 events of the selected kind, newest first; malformed events are kept">
	{#snippet actions()}
		<label class="flex items-center gap-1 text-xs"
			>Kind
			<select bind:value={kindFilter} class="bg-background rounded border px-1 py-0.5 text-xs">
				<option value="all">all</option>
				{#each kinds as kind (kind)}<option value={kind}>{kind}</option>{/each}
			</select>
		</label>
		<Button size="sm" variant="outline" disabled={telemetry.raw.length === 0} onclick={download}>Save JSONL</Button>
	{/snippet}
	{#if visible.length === 0}
		<Empty title="No events yet">Nothing has been published on this stream.</Empty>
	{:else}
		<div class="max-h-96 overflow-auto rounded-md border">
			<table class="w-full text-xs">
				<caption class="sr-only">Events</caption>
				<thead class="bg-muted/60 sticky top-0 text-left">
					<tr>
						<th scope="col" class="px-2 py-1 font-medium">Seq</th>
						<th scope="col" class="px-2 py-1 font-medium">Elapsed</th>
						<th scope="col" class="px-2 py-1 font-medium">Kind</th>
						<th scope="col" class="px-2 py-1 font-medium">Summary</th>
					</tr>
				</thead>
				<tbody class="font-mono">
					{#each visible as event (`${event.envelope.attempt_id}:${event.envelope.sequence}`)}
						<tr class={['border-t align-top', (event.type === 'invalid' || event.type === 'failure') && 'text-destructive']}>
							<td class="px-2 py-1 tabular-nums">{event.envelope.sequence}</td>
							<td class="px-2 py-1 tabular-nums">{millis(event.envelope.elapsed_ms)}</td>
							<td class="px-2 py-1">{event.envelope.kind}</td>
							<td class="px-2 py-1">
								<details>
									<summary class="cursor-pointer">{summary(event) || 'payload'}</summary>
									<pre class="bg-muted/40 mt-1 max-w-full overflow-x-auto rounded p-2 whitespace-pre-wrap">{JSON.stringify(event.envelope.payload, null, 2)}</pre>
								</details>
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}
</Panel>
