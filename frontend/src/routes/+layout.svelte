<script lang="ts">
	import './layout.css';
	import favicon from '#lib/assets/favicon.svg';
	import { ModeWatcher, toggleMode, mode } from 'mode-watcher';
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
	import * as Sidebar from '#lib/components/ui/sidebar/index.js';
	import Activity from '@lucide/svelte/icons/activity';
	import Boxes from '@lucide/svelte/icons/boxes';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import Database from '@lucide/svelte/icons/database';
	import FlaskConical from '@lucide/svelte/icons/flask-conical';
	import LayoutDashboard from '@lucide/svelte/icons/layout-dashboard';
	import ListChecks from '@lucide/svelte/icons/list-checks';
	import Microscope from '@lucide/svelte/icons/microscope';
	import Moon from '@lucide/svelte/icons/moon';
	import Network from '@lucide/svelte/icons/network';
	import Package from '@lucide/svelte/icons/package';
	import Repeat from '@lucide/svelte/icons/repeat';
	import SquareTerminal from '@lucide/svelte/icons/square-terminal';
	import Sun from '@lucide/svelte/icons/sun';
	import Type from '@lucide/svelte/icons/type';
	import Zap from '@lucide/svelte/icons/zap';
	import { remote } from '#lib/api/remote.svelte.js';
	import * as api from '#lib/api/endpoints.js';
	import { provideStudio } from '#lib/studio.svelte.js';
	import { age, eur } from '#lib/format.js';
import { QueryClientProvider } from '@tanstack/svelte-query';
import { onDestroy } from 'svelte';
import { Toaster } from '#lib/components/ui/sonner/index.js';
import { createStudioQueryClient } from '#lib/query/client.js';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	const capabilities = remote(() => api.capabilities, { intervalMs: 5000 });
	const energy = remote(() => api.energy, { intervalMs: 10000 });
	let now = $state(Date.now());
	$effect(() => {
		const timer = setInterval(() => (now = Date.now()), 1000);
		return () => clearInterval(timer);
	});

	provideStudio({
		capabilities,
		energy,
		get now() {
			return now;
		}
	});

	const nav = [
		{
			group: 'Operate',
			items: [
				{ href: resolve('/'), label: 'Overview', icon: LayoutDashboard },
				{ href: resolve('/jobs'), label: 'Jobs', icon: ListChecks },
				{ href: resolve('/energy'), label: 'Energy', icon: Zap }
			]
		},
		{
			group: 'Data',
			items: [
				{ href: resolve('/datasets'), label: 'Datasets', icon: Database },
				{ href: resolve('/tokenizers'), label: 'Tokenizers', icon: Type }
			]
		},
		{
			group: 'Models',
			items: [
				{ href: resolve('/architecture'), label: 'Architecture', icon: Network },
				{ href: resolve('/runs'), label: 'Runs', icon: Activity },
				{ href: resolve('/checkpoints'), label: 'Checkpoints & exports', icon: Package }
			]
		},
		{
			group: 'Research',
			items: [
				{ href: resolve('/experiments'), label: 'Experiments', icon: FlaskConical },
				{ href: resolve('/lab'), label: 'Scaling & recurrence', icon: Repeat },
				{ href: resolve('/playground'), label: 'Playground', icon: SquareTerminal },
				{ href: resolve('/interpretability'), label: 'Interpretability', icon: Microscope }
			]
		},
		{ group: 'Learn', items: [{ href: resolve('/learning'), label: 'Learning guide', icon: BookOpen }] }
	];

	const active = (href: string) =>
		href === resolve('/') ? page.url.pathname === href : page.url.pathname.startsWith(href);

	const health = $derived(capabilities.value?.health);

// One query cache per mounted Studio shell, dropped with it.
const queryClient = createStudioQueryClient();
onDestroy(() => queryClient.clear());
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
	<title>LiLLM Studio</title>
</svelte:head>

<ModeWatcher />
<a
	href="#main"
	class="bg-background sr-only z-50 rounded-md border px-3 py-2 focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
	>Skip to content</a
>

<QueryClientProvider client={queryClient}>
<Sidebar.Provider>
	<Sidebar.Root collapsible="icon">
		<Sidebar.Header>
			<a href={resolve('/')} class="flex items-center gap-2 px-2 py-1.5">
				<Boxes class="size-5 shrink-0" aria-hidden="true" />
				<span class="truncate text-sm font-semibold group-data-[collapsible=icon]:hidden">LiLLM Studio</span>
			</a>
		</Sidebar.Header>
		<Sidebar.Content>
			<nav aria-label="Studio">
				{#each nav as section (section.group)}
					<Sidebar.Group>
						<Sidebar.GroupLabel>{section.group}</Sidebar.GroupLabel>
						<Sidebar.GroupContent>
							<Sidebar.Menu>
								{#each section.items as item (item.href)}
									<Sidebar.MenuItem>
										<Sidebar.MenuButton isActive={active(item.href)} tooltipContent={item.label}>
											{#snippet child({ props })}
												<a
													href={item.href}
													{...props}
													aria-current={active(item.href) ? 'page' : undefined}
												>
													<item.icon aria-hidden="true" />
													<span>{item.label}</span>
												</a>
											{/snippet}
										</Sidebar.MenuButton>
									</Sidebar.MenuItem>
								{/each}
							</Sidebar.Menu>
						</Sidebar.GroupContent>
					</Sidebar.Group>
				{/each}
			</nav>
		</Sidebar.Content>
		<Sidebar.Rail />
	</Sidebar.Root>

	<Sidebar.Inset>
		<header
			class="bg-background/95 supports-backdrop-filter:bg-background/80 sticky top-0 z-10 flex min-h-12 flex-wrap items-center gap-x-4 gap-y-1 border-b px-3 py-1.5 backdrop-blur"
		>
			<Sidebar.Trigger aria-label="Toggle navigation" />
			<ul aria-label="Control-plane status" class="flex min-w-0 flex-1 flex-wrap items-center gap-x-4 gap-y-1 text-xs">
				{#if capabilities.error && !capabilities.value}
					<li class="text-destructive font-medium">Control plane unreachable: {capabilities.error.message}</li>
				{:else if health}
					<li class="flex items-center gap-1.5">
						<span
							class={['size-2 rounded-full', health.worker_ready ? 'bg-success' : 'bg-destructive']}
							aria-hidden="true"
						></span>
						Worker {health.worker_ready ? 'online' : 'offline'}{#if health.latest_heartbeat_at}
							<span class="text-muted-foreground">· heartbeat {age(health.latest_heartbeat_at, now)}</span>{/if}
					</li>
					<li>
						CPU {health.cpu_available ? 'available' : 'unavailable'} · CUDA {health.cuda_available
							? 'available'
							: 'unavailable'}
					</li>
					<li class={health.measurement_approved ? '' : 'text-warning font-medium'}>
						Electricity {health.measurement_approved
							? `approved (${capabilities.value?.electricity_source ?? 'unknown source'})`
							: 'not approved: new work is blocked'}
					</li>
					{#if energy.value}
						<li>
							Budget remaining <span class="font-mono tabular-nums">{eur(energy.value.budget_remaining_micro_eur)}</span>
							{#if energy.value.held_micro_eur > 0}<span class="text-muted-foreground">
									· held {eur(energy.value.held_micro_eur)}</span
								>{/if}
						</li>
					{/if}
					{#if capabilities.stale}<li class="text-warning">status stale</li>{/if}
				{:else}
					<li class="text-muted-foreground">Connecting to control plane…</li>
				{/if}
			</ul>
			<button
				type="button"
				onclick={toggleMode}
				class="hover:bg-muted rounded-md p-1.5"
				aria-label={mode.current === 'dark' ? 'Use light theme' : 'Use dark theme'}
			>
				{#if mode.current === 'dark'}<Sun class="size-4" />{:else}<Moon class="size-4" />{/if}
			</button>
		</header>
		<!-- Sidebar.Inset is already the page's main landmark; this is the skip-link target. -->
		<div id="main" tabindex="-1" class="mx-auto flex w-full max-w-[1600px] min-w-0 flex-col gap-4 p-4 outline-none md:p-6">
			{@render children()}
		</div>
	</Sidebar.Inset>
</Sidebar.Provider>
<Toaster />
</QueryClientProvider>
