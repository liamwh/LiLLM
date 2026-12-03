<!-- Why an action is disabled, next to the disabled control. -->
<script lang="ts">
	import type { Gate } from '#lib/studio.svelte.js';

	let { gate, id }: { gate: Gate; id?: string } = $props();
</script>

{#if !gate.allowed}
	<p {id} class="text-warning text-xs">{gate.reason}</p>
{/if}
