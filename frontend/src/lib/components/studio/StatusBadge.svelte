<!-- Lifecycle state with a colour tone and the literal state name (colour is never the only cue). -->
<script lang="ts">
	import { label } from '#lib/format.js';

	let { status }: { status: string } = $props();

	const tone = $derived(
		['completed', 'ready', 'validated'].includes(status)
			? 'border-success/40 text-success'
			: ['running', 'validating', 'reserved', 'queued', 'reconciling'].includes(status)
				? 'border-info/40 text-info'
				: ['failed', 'budget_stopped', 'interrupted'].includes(status)
					? 'border-destructive/40 text-destructive'
					: ['unsupported', 'cancel_requested', 'stopping'].includes(status)
						? 'border-warning/50 text-warning'
						: 'text-muted-foreground'
	);
</script>

<span class={['inline-flex h-5 items-center gap-1 rounded-full border px-2 text-xs font-medium whitespace-nowrap', tone]}>
	{#if status === 'running'}<span class="bg-info size-1.5 rounded-full motion-safe:animate-pulse" aria-hidden="true"></span>{/if}
	{label(status)}
</span>
