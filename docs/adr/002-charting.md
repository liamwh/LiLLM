# ADR-002: Charting

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Training curves, attention heatmaps and embeddings need interaction, not bespoke rendering.

## Decision

Use Apache ECharts directly through reusable Svelte components, with modular imports, lifecycle disposal and accessible textual summaries.

## Alternatives considered

Chart.js is excellent for simple charts; uPlot specialises in time series; Plotly has broad scientific capabilities; Rust SVG adds maintenance.

## Consequences and trade-offs

One frontend charting dependency; batch updates, bound point counts and downsample without obscuring spikes.

## Validation / evidence still needed

Verify resize, cleanup, live updates, zoom and heatmaps with explicitly labelled fixture data.

## References

- [Apache ECharts](https://echarts.apache.org/en/index.html)
