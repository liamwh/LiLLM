<!--
	Thin ECharts host (ADR-002). Owns one Canvas instance per element: created on
	attach, resized by a ResizeObserver, disposed on detach, so navigation leaks no
	instance or listener. Option updates merge series so zoom and legend state survive
	live data. Charts sharing `group` have linked zoom and tooltips.
-->
<script lang="ts">
	import { mode } from 'mode-watcher';
	import { echarts, prefersReducedMotion, type EChartsCoreOption } from '#lib/charts/echarts.js';

	interface Props {
		option: EChartsCoreOption;
		/** Accessible name of the canvas; the textual equivalent lives next to the chart. */
		label: string;
		group?: string;
		class?: string;
	}

	let { option, label, group, class: className = 'h-72' }: Props = $props();
	let chart = $state.raw<ReturnType<typeof echarts.init> | null>(null);

	const host = (node: HTMLDivElement) => {
		const instance = echarts.init(node, mode.current === 'dark' ? 'dark' : undefined, { renderer: 'canvas' });
		const observer = new ResizeObserver(() => instance.resize());
		observer.observe(node);
		chart = instance;
		return () => {
			observer.disconnect();
			instance.dispose();
			// A theme change re-creates the host before the old one is torn down.
			if (chart === instance) chart = null;
		};
	};

	$effect(() => {
		if (!chart) return;
		chart.group = group ?? '';
		if (group) echarts.connect(group);
	});

	$effect(() => {
		chart?.setOption(
			{ backgroundColor: 'transparent', animation: !prefersReducedMotion(), ...option },
			{ replaceMerge: ['series'], lazyUpdate: true }
		);
	});
</script>

{#key mode.current}
	<div {@attach host} class={className} role="img" aria-label={label}></div>
{/key}
