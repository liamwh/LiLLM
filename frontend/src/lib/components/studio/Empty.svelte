<script lang="ts">
	import type { Snippet } from 'svelte';

	let { title, children }: { title: string; children?: Snippet } = $props();
</script>

<div class="text-muted-foreground rounded-md border border-dashed p-6 text-center text-sm">
	<p class="text-foreground font-medium">{title}</p>
	{#if children}<div class="mt-1">{@render children()}</div>{/if}
</div>
