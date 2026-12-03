<!-- Titled section of a page. -->
<script lang="ts">
	import type { Snippet } from 'svelte';

	let {
		title,
		description,
		actions,
		children,
		class: className = ''
	}: { title: string; description?: string; actions?: Snippet; children: Snippet; class?: string } = $props();
	const id = $props.id();
</script>

<section aria-labelledby={id} class={['bg-card flex min-w-0 flex-col gap-3 rounded-lg border p-4', className]}>
	<div class="flex flex-wrap items-start justify-between gap-2">
		<div class="min-w-0">
			<h2 {id} class="text-sm font-semibold">{title}</h2>
			{#if description}<p class="text-muted-foreground text-xs">{description}</p>{/if}
		</div>
		{#if actions}<div class="flex items-center gap-2">{@render actions()}</div>{/if}
	</div>
	{@render children()}
</section>
