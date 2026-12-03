<!-- A typed Studio failure with the server code, request ID and how to unblock it. -->
<script lang="ts">
	import CircleAlert from '@lucide/svelte/icons/circle-alert';
	import { describeFailure, guidanceFor, type StudioFailure } from '#lib/api/errors.js';

	let { error, title = 'Request failed' }: { error: StudioFailure; title?: string } = $props();
	const guidance = $derived(guidanceFor(error));
</script>

<div role="alert" class="border-destructive/40 bg-destructive/5 flex gap-3 rounded-md border p-3 text-sm">
	<CircleAlert class="text-destructive mt-0.5 size-4 shrink-0" aria-hidden="true" />
	<div class="min-w-0 space-y-1">
		<p class="font-medium">{title}</p>
		<p class="text-muted-foreground break-words">{describeFailure(error)}</p>
		{#if guidance}<p>{guidance}</p>{/if}
		{#if error._tag === 'HttpError' && error.requestId}
			<p class="text-muted-foreground font-mono text-xs">request {error.requestId}</p>
		{/if}
	</div>
</div>
