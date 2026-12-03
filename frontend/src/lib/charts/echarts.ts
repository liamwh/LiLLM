/**
 * Modular ECharts registration (ADR-002): only the chart types and components the
 * Studio uses, with the Canvas renderer.
 */
import * as echarts from 'echarts/core';
import { BarChart, HeatmapChart, LineChart, ScatterChart } from 'echarts/charts';
import {
	AriaComponent,
	DataZoomComponent,
	GridComponent,
	LegendComponent,
	MarkLineComponent,
	TooltipComponent,
	VisualMapComponent
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

echarts.use([
	LineChart,
	BarChart,
	HeatmapChart,
	ScatterChart,
	AriaComponent,
	DataZoomComponent,
	GridComponent,
	LegendComponent,
	MarkLineComponent,
	TooltipComponent,
	VisualMapComponent,
	CanvasRenderer
]);

export { echarts };
export type { EChartsCoreOption } from 'echarts/core';

/**
 * Resolve a theme token to an `rgb()` string. Canvas rasterises any CSS colour, so
 * oklch tokens become values ECharts can blend for hover and emphasis states.
 */
export const themeColor = (token: string): string => {
	const value = getComputedStyle(document.documentElement).getPropertyValue(`--${token}`).trim();
	const canvas = document.createElement('canvas');
	canvas.width = 1;
	canvas.height = 1;
	const context = canvas.getContext('2d', { willReadFrequently: true });
	if (!context || !value) return '#808080';
	context.fillStyle = value;
	context.fillRect(0, 0, 1, 1);
	const [r = 128, g = 128, b = 128] = context.getImageData(0, 0, 1, 1).data;
	return `rgb(${r}, ${g}, ${b})`;
};

export const prefersReducedMotion = () => globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
