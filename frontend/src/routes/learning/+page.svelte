<script lang="ts">
	import { resolve } from '$app/paths';
	import BarChart from '#lib/components/studio/BarChart.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import { real } from '#lib/format.js';

	const chapters = [
		{ file: 'docs/learning/chapters/01-foundations.md', title: 'Foundations', sections: [
			['1. Splits, bytes and BPE', resolve('/tokenizers')],
			['2. Scalar autodiff', null],
			['3. Transformer forward pass', resolve('/architecture')],
			['4. Loss, backward and precision', resolve('/runs')],
			['5. AdamW, Muon and WSD', resolve('/runs')],
			['6. Batches, stability and exact restart', resolve('/checkpoints')],
			['7. Scaling and electricity', resolve('/energy')]
		] },
		{ file: 'docs/learning/chapters/02-adaptation-and-inference.md', title: 'Adaptation and inference', sections: [
			['8. SFT and LoRA', resolve('/runs')],
			['9. DPO, GRPO and reward hacking', resolve('/runs')],
			['10. Distillation', resolve('/runs')],
			['11. Sampling, KV cache and quantisation', resolve('/playground')],
			['12. Interpretation and experiment design', resolve('/interpretability')],
			['13. Shared-weight depth recurrence', resolve('/lab')]
		] },
		{ file: 'docs/learning/chapters/03-measurement.md', title: 'Artefacts and measurement', sections: [
			['14. Portable artefacts and Parquet', resolve('/checkpoints')],
			['15. Statistical baselines, curriculum and exposure', resolve('/datasets')],
			['16. EMA, finite checkpoint averages and training horizon', resolve('/checkpoints')],
			['17. MFU, goodput and comparable resource cuts', resolve('/runs')]
		] }
	] as const;

	// Illustrative only: the worker's Rust sampler is authoritative (Playground shows its real output).
	let logitsText = $state('2.0, 1.0, 0.5, -1.0');
	let temperature = $state(1);
	let topK = $state(0);
	const logits = $derived(logitsText.split(/[\s,]+/).filter(Boolean).map(Number).filter(Number.isFinite).slice(0, 12));
	const distribution = $derived.by(() => {
		if (logits.length === 0 || !(temperature > 0)) return { before: [], after: [] };
		const softmax = (values: number[]) => {
			const max = Math.max(...values);
			const exp = values.map((value) => Math.exp((value - max) / temperature));
			const sum = exp.reduce((total, value) => total + value, 0);
			return exp.map((value) => value / sum);
		};
		const before = softmax(logits);
		const keep = topK > 0 ? new Set([...logits.keys()].sort((a, b) => (logits[b] ?? 0) - (logits[a] ?? 0)).slice(0, topK)) : null;
		const filtered = before.map((p, index) => (keep && !keep.has(index) ? 0 : p));
		const total = filtered.reduce((sum, value) => sum + value, 0);
		return { before, after: filtered.map((value) => value / total) };
	});
</script>

<PageHeader
	title="Learning guide"
	description="Seventeen chapters that follow the CPU fixture through the real CLI and control plane. Each section links to the Studio page where you can observe the same mechanism on your own runs."
/>

<div class="grid gap-4 xl:grid-cols-3">
	{#each chapters as chapter (chapter.file)}
		<Panel title={chapter.title} description={chapter.file}>
			<ol class="flex flex-col gap-1 text-sm">
				{#each chapter.sections as [title, href] (title)}
					<li class="flex items-baseline justify-between gap-2">
						<span>{title}</span>
						{#if href}<a class="text-xs underline-offset-2 hover:underline" {href}>open in Studio</a>{:else}<span class="text-muted-foreground text-xs">CLI exercise</span>{/if}
					</li>
				{/each}
			</ol>
		</Panel>
	{/each}
</div>

<Panel title="Run the fixture yourself" description="The guide's exercises use the real worker in a temporary home">
	<pre class="bg-muted/40 overflow-x-auto rounded p-3 text-xs">nix develop --offline
export SQLX_OFFLINE=true
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(=cpu_fixture_through_cli_worker)' --no-capture</pre>
	<p class="text-muted-foreground text-xs">
		The scalar autodiff exercise (chapter 2) is checked against independent finite differences in the Rust test suite. Sources and pins are in
		docs/research/README.md.
	</p>
</Panel>

<Panel title="Temperature and top-k (illustrative)" description="Computed in your browser from numbers you type. Not model output and not the worker's sampler.">
	<div class="flex flex-wrap items-end gap-3 text-sm">
		<label class="space-y-1"><span class="block font-medium">Logits (up to 12)</span>
			<input bind:value={logitsText} class="bg-background w-64 rounded-md border px-2 py-1 font-mono" /></label
		>
		<label class="space-y-1"><span class="block font-medium">Temperature {real(temperature, 3)}</span>
			<input type="range" min="0.1" max="3" step="0.05" bind:value={temperature} /></label
		>
		<label class="space-y-1"><span class="block font-medium">Top-k (0 = off)</span>
			<input type="number" min="0" max={logits.length} bind:value={topK} class="bg-background w-20 rounded-md border px-2 py-1" /></label
		>
	</div>
	{#if distribution.before.length > 0}
		<BarChart
			title="Probability before and after the top-k filter (illustrative)"
			categories={logits.map((logit, index) => `#${index} (logit ${logit})`)}
			series={[
				{ name: 'softmax(logits / T)', values: distribution.before },
				{ name: 'after top-k, renormalised', values: distribution.after }
			]}
			xName="candidate token"
			yName="probability"
			source="illustrative calculation in the browser"
		/>
		<p class="text-muted-foreground text-xs">
			Lower temperature sharpens the distribution; top-k removes the tail and renormalises. The Playground reports the actual post-filter
			probabilities of each generated token.
		</p>
	{/if}
</Panel>
