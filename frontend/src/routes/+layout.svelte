<script lang="ts">
	import './layout.css';
	import favicon from '#lib/assets/favicon.svg';
	import type { LayoutProps } from './$types';
	import { QueryClientProvider } from '@tanstack/svelte-query';
	import { ModeWatcher } from 'mode-watcher';
	import { onDestroy } from 'svelte';
	import { Toaster } from '#lib/components/ui/sonner/index.js';
	import { createStudioQueryClient } from '#lib/query/client.js';

	let { children }: LayoutProps = $props();

	// One query cache per mounted Studio shell, dropped with it.
	const queryClient = createStudioQueryClient();
	onDestroy(() => queryClient.clear());
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
</svelte:head>

<!-- Tracks the system colour scheme so shadcn tokens and the toaster agree. -->
<ModeWatcher />

<QueryClientProvider client={queryClient}>
	{@render children()}
	<Toaster />
</QueryClientProvider>
