<!--
	Measured series as lines with units on both axes, a series legend, inside and
	slider zoom, min/max-preserving downsampling and visible gaps (null breaks a line).
	A text summary and a bounded data table give the same information without the canvas.
-->
<script lang="ts" module>
	export interface Series {
		readonly name: string;
		/** `[x, y]`; `y = null` marks a gap that must not be interpolated. */
		readonly points: ReadonlyArray<readonly [number, number | null]>;
	}
</script>

<script lang="ts">
	import { mode } from 'mode-watcher';
	import EChart from './EChart.svelte';
	import { themeColor } from '#lib/charts/echarts.js';
	import { real } from '#lib/format.js';

	interface Props {
		title: string;
		series: readonly Series[];
		/** Axis names must carry units, e.g. `optimizer step` or `train CE (nats)`. */
		xName: string;
		yName: string;
		yLog?: boolean;
		group?: string;
		/** Where the numbers come from, shown under the chart. */
		source: string;
		class?: string;
	}

	let { title, series, xName, yName, yLog = false, group, source, class: className = 'h-64' }: Props = $props();

	const palette = $derived.by(() => {
		mode.current;
		return {
			series: ['chart-1', 'chart-2', 'chart-3', 'chart-4', 'chart-5'].map(themeColor),
			text: themeColor('muted-foreground'),
			grid: themeColor('border')
		};
	});

	const option = $derived({
		color: palette.series,
		grid: { left: 64, right: 20, top: 36, bottom: 64 },
		legend: { top: 0, type: 'scroll', textStyle: { color: palette.text } },
		tooltip: { trigger: 'axis', valueFormatter: (value: unknown) => (typeof value === 'number' ? real(value) : '—') },
		dataZoom: [
			{ type: 'inside', filterMode: 'none' },
			{ type: 'slider', filterMode: 'none', height: 18, bottom: 8 }
		],
		xAxis: {
			type: 'value',
			name: xName,
			nameLocation: 'middle',
			nameGap: 26,
			scale: true,
			axisLabel: { color: palette.text },
			splitLine: { lineStyle: { color: palette.grid } }
		},
		yAxis: {
			type: yLog ? 'log' : 'value',
			name: yName,
			nameLocation: 'middle',
			nameGap: 48,
			scale: true,
			axisLabel: { color: palette.text, formatter: (value: number) => real(value, 3) },
			splitLine: { lineStyle: { color: palette.grid } }
		},
		series: series.map((entry) => ({
			name: entry.name,
			type: 'line',
			showSymbol: entry.points.length < 40,
			symbolSize: 4,
			connectNulls: false,
			sampling: 'minmax',
			large: entry.points.length > 5000,
			data: entry.points
		}))
	});

	const summary = $derived(
		series.map((entry) => {
			const values = entry.points.flatMap(([, y]) => (y === null ? [] : [y]));
			return {
				name: entry.name,
				count: values.length,
				gaps: entry.points.length - values.length,
				latest: values.at(-1),
				min: values.length ? Math.min(...values) : undefined,
				max: values.length ? Math.max(...values) : undefined
			};
		})
	);

	const rows = $derived.by(() => {
		const xs = [...new Set(series.flatMap((entry) => entry.points.map(([x]) => x)))].sort((a, b) => a - b);
		const lookup = series.map((entry) => new Map(entry.points.map(([x, y]) => [x, y])));
		return { total: xs.length, rows: xs.slice(-50).map((x) => ({ x, values: lookup.map((map) => map.get(x)) })) };
	});

	const empty = $derived(series.every((entry) => entry.points.length === 0));
</script>

<figure class="flex flex-col gap-2">
	<figcaption class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
		<span class="text-sm font-medium">{title}</span>
		<span class="text-muted-foreground text-xs">{source}</span>
	</figcaption>
	{#if empty}
		<p class="text-muted-foreground rounded-md border border-dashed p-6 text-center text-sm">
			No observations recorded yet for {title.toLowerCase()}.
		</p>
	{:else}
		<EChart {option} {group} class={className} label={`${title}: ${yName} against ${xName}`} />
		<ul class="text-muted-foreground grid gap-x-4 text-xs sm:grid-cols-2">
			{#each summary as item (item.name)}
				<li>
					<span class="text-foreground font-medium">{item.name}</span>: {item.count} points{#if item.latest !== undefined},
						latest {real(item.latest)}, min {real(item.min ?? 0)}, max {real(item.max ?? 0)}{/if}{#if item.gaps > 0},
						{item.gaps} missing{/if}
				</li>
			{/each}
		</ul>
		<details class="text-xs">
			<summary class="text-muted-foreground hover:text-foreground cursor-pointer select-none">
				Data table ({Math.min(50, rows.total)} most recent of {rows.total} x values)
			</summary>
			<div class="mt-2 max-h-64 overflow-auto rounded-md border">
				<table class="w-full font-mono tabular-nums">
					<caption class="sr-only">{title}</caption>
					<thead class="bg-muted/60 sticky top-0">
						<tr>
							<th scope="col" class="px-2 py-1 text-left font-medium">{xName}</th>
							{#each series as entry (entry.name)}
								<th scope="col" class="px-2 py-1 text-right font-medium">{entry.name}</th>
							{/each}
						</tr>
					</thead>
					<tbody>
						{#each rows.rows as row (row.x)}
							<tr class="border-t">
								<td class="px-2 py-0.5">{real(row.x)}</td>
								{#each row.values as value, index (index)}
									<td class="px-2 py-0.5 text-right">{value === undefined || value === null ? '—' : real(value)}</td>
								{/each}
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</details>
	{/if}
</figure>
