<!--
	Categorical counts (histograms with explicit bin labels) with a table equivalent.
-->
<script lang="ts">
	import { mode } from 'mode-watcher';
	import EChart from './EChart.svelte';
	import { themeColor } from '#lib/charts/echarts.js';
	import { real } from '#lib/format.js';

	interface Props {
		title: string;
		categories: readonly string[];
		series: ReadonlyArray<{ name: string; values: readonly number[] }>;
		xName: string;
		yName: string;
		source: string;
		class?: string;
		horizontal?: boolean;
	}

	let { title, categories, series, xName, yName, source, class: className = 'h-56', horizontal = false }: Props = $props();

	const palette = $derived.by(() => {
		mode.current;
		return {
			series: ['chart-1', 'chart-2', 'chart-3', 'chart-4', 'chart-5'].map(themeColor),
			text: themeColor('muted-foreground'),
			grid: themeColor('border')
		};
	});

	const categoryAxis = $derived({
		type: 'category',
		data: categories,
		name: xName,
		nameLocation: 'middle',
		nameGap: horizontal ? 90 : 28,
		axisLabel: { color: palette.text, interval: 0, rotate: horizontal || categories.length < 6 ? 0 : 30 }
	});
	const valueAxis = $derived({
		type: 'value',
		name: yName,
		nameLocation: 'middle',
		nameGap: horizontal ? 28 : 44,
		axisLabel: { color: palette.text },
		splitLine: { lineStyle: { color: palette.grid } }
	});

	const option = $derived({
		color: palette.series,
		grid: { left: horizontal ? 110 : 56, right: 16, top: series.length > 1 ? 32 : 12, bottom: 56 },
		legend: series.length > 1 ? { top: 0, textStyle: { color: palette.text } } : undefined,
		tooltip: { trigger: 'axis' },
		xAxis: horizontal ? valueAxis : categoryAxis,
		yAxis: horizontal ? categoryAxis : valueAxis,
		series: series.map((entry) => ({ name: entry.name, type: 'bar', data: entry.values }))
	});
</script>

<figure class="flex flex-col gap-2">
	<figcaption class="flex flex-wrap items-baseline justify-between gap-x-4">
		<span class="text-sm font-medium">{title}</span>
		<span class="text-muted-foreground text-xs">{source}</span>
	</figcaption>
	<EChart {option} class={className} label={`${title}: ${yName} by ${xName}`} />
	<details class="text-xs">
		<summary class="text-muted-foreground hover:text-foreground cursor-pointer select-none">Data table</summary>
		<div class="mt-2 max-h-64 overflow-auto rounded-md border">
			<table class="w-full font-mono tabular-nums">
				<caption class="sr-only">{title}</caption>
				<thead class="bg-muted/60 sticky top-0">
					<tr>
						<th scope="col" class="px-2 py-1 text-left font-medium">{xName}</th>
						{#each series as entry (entry.name)}<th scope="col" class="px-2 py-1 text-right font-medium">{entry.name}</th>{/each}
					</tr>
				</thead>
				<tbody>
					{#each categories as category, index (category)}
						<tr class="border-t">
							<td class="px-2 py-0.5">{category}</td>
							{#each series as entry (entry.name)}<td class="px-2 py-0.5 text-right">{real(entry.values[index] ?? 0)}</td>{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</details>
</figure>
