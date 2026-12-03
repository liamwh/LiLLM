<!-- Short identifier with the full UUID available to assistive technology and on hover. -->
<script lang="ts">
	import { shortId } from '#lib/format.js';

	let { id, href }: { id: string; href?: string } = $props();
</script>

{#if href}
	<a {href} class="font-mono text-xs underline-offset-2 hover:underline" title={id}>
		{shortId(id)}<span class="sr-only"> ({id})</span>
	</a>
{:else}
	<span class="font-mono text-xs" title={id}>{shortId(id)}<span class="sr-only"> ({id})</span></span>
{/if}
