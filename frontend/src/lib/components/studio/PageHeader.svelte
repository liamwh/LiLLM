<script lang="ts">
	import type { Snippet } from 'svelte';

	let { title, description, actions }: { title: string; description?: string; actions?: Snippet } = $props();
</script>

<header class="flex flex-wrap items-end justify-between gap-3 border-b pb-4">
	<div class="min-w-0 space-y-1">
		<h1 class="text-xl font-semibold tracking-tight">{title}</h1>
		{#if description}<p class="text-muted-foreground max-w-3xl text-sm">{description}</p>{/if}
	</div>
	{#if actions}<div class="flex flex-wrap items-center gap-2">{@render actions()}</div>{/if}
</header>
