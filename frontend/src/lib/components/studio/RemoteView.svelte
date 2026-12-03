<!--
	Renders the explicit states of a remote value: loading, failed (nothing to show),
	stale (last good value plus the refresh error) and loaded.
-->
<script lang="ts" generics="A">
	import type { Snippet } from 'svelte';
	import type { Remote } from '#lib/api/remote.svelte.js';
	import Failure from './Failure.svelte';

	let { remote, what, children }: { remote: Remote<A>; what: string; children: Snippet<[A]> } = $props();
</script>

{#if remote.value !== undefined}
	{#if remote.stale && remote.error}
		<p role="status" class="text-warning text-xs">
			Showing the last successful {what}; refresh failed: {remote.error.message}
		</p>
	{/if}
	{@render children(remote.value)}
{:else if remote.error}
	<Failure error={remote.error} title={`Could not load ${what}`} />
{:else}
	<p role="status" aria-live="polite" class="text-muted-foreground text-sm">Loading {what}…</p>
{/if}
