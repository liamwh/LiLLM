<!-- Definition list for facts about one resource. Values are rendered by the caller. -->
<script lang="ts">
	import type { Snippet } from 'svelte';

	let { children, class: className = '' }: { children: Snippet; class?: string } = $props();
</script>

<dl class={['grid grid-cols-[minmax(8rem,auto)_1fr] gap-x-4 gap-y-1.5 text-sm', className]}>
	{@render children()}
</dl>
