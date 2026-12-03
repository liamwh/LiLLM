<script lang="ts">
	import { Schema } from 'effect';
	import * as api from '#lib/api/endpoints.js';
	import type { ModelInspection } from '#lib/api/contract.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import BarChart from '#lib/components/studio/BarChart.svelte';
	import Failure from '#lib/components/studio/Failure.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import { count, label, real } from '#lib/format.js';
	import { toToml } from '#lib/toml.js';

	const Shape = Schema.Struct({
		schema_version: Schema.Number,
		family: Schema.String,
		shape: Schema.Struct({
			vocab_size: Schema.Number,
			d_model: Schema.Number,
			n_layers: Schema.Number,
			n_q_heads: Schema.Number,
			n_kv_heads: Schema.Number,
			d_head: Schema.Number,
			context_length: Schema.Number,
			mlp: Schema.Struct({ activation: Schema.String, hidden: Schema.Number })
		}),
		embeddings: Schema.Struct({ tied: Schema.Boolean }),
		loop: Schema.optional(
			Schema.NullOr(
				Schema.Struct({
					prelude_layers: Schema.Number,
					core_layers: Schema.Number,
					coda_layers: Schema.Number,
					max_inference_loops: Schema.Number,
					injection: Schema.String,
					train_loops: Schema.optional(Schema.NullOr(Schema.Number)),
					variable_loops: Schema.optional(Schema.NullOr(Schema.Struct({ min: Schema.Number, max: Schema.Number })))
				})
			)
		)
	});

	const presets = ['micro', 'tiny', 'small', 'medium', 'base'] as const;
	let preset = $state<(typeof presets)[number]>('micro');
	const profile = remote(() => api.inspectProfile(preset));

	let toml = $state('');
	const inspect = action((text: string) => api.inspectModel(text));
	let mode = $state<'preset' | 'custom'>('preset');
	const current: ModelInspection | undefined = $derived(mode === 'preset' ? profile.value : inspect.result);

	const config = $derived.by(() => {
		if (!current) return null;
		const decoded = Schema.decodeUnknownOption(Shape)(current.config_json);
		return decoded._tag === 'Some' ? decoded.value : null;
	});

	const editPreset = () => {
		if (!profile.value) return;
		toml = toToml(profile.value.config_json);
		mode = 'custom';
		inspect.reset();
	};

	/** Group tensors by physical block (or top-level role) for the allocation chart. */
	const allocation = $derived.by(() => {
		const groups = new Map<string, number>();
		for (const tensor of current?.tensors ?? []) {
			const match = /^blocks\.(\d+)\./.exec(tensor.name);
			const key = match ? `block ${match[1]}` : tensor.name;
			groups.set(key, (groups.get(key) ?? 0) + tensor.parameter_count);
		}
		return [...groups.entries()];
	});
	const byRole = $derived.by(() => {
		const roles = new Map<string, number>();
		for (const tensor of current?.tensors ?? []) {
			const role = /attn_norm|ffn_norm|_norm|output_norm/.test(tensor.name)
				? 'normalisation'
				: /attn_/.test(tensor.name)
					? 'attention'
					: /ffn_/.test(tensor.name)
						? 'feed-forward'
						: /embd|output/.test(tensor.name)
							? 'embedding / output'
							: 'other';
			roles.set(role, (roles.get(role) ?? 0) + tensor.parameter_count);
		}
		return [...roles.entries()];
	});

	const gqa = $derived.by(() => {
		if (!config) return null;
		const { d_model, n_q_heads, n_kv_heads, d_head, n_layers } = config.shape;
		const kv = 2 * n_kv_heads * d_head * d_model * n_layers;
		const mha = 2 * n_q_heads * d_head * d_model * n_layers;
		return { kv, mha, saved: mha - kv, group: n_q_heads / n_kv_heads };
	});

	const blocks = $derived.by(() => {
		const loop = config?.loop;
		if (!config || !loop) return null;
		const ids = (from: number, length: number) => Array.from({ length }, (_, index) => from + index);
		const prelude = ids(0, loop.prelude_layers);
		const core = ids(loop.prelude_layers, loop.core_layers);
		const coda = ids(loop.prelude_layers + loop.core_layers, loop.coda_layers);
		const train = loop.train_loops ?? null;
		const logical = (r: number) => loop.prelude_layers + loop.core_layers * r + loop.coda_layers;
		return { prelude, core, coda, train, variable: loop.variable_loops ?? null, max: loop.max_inference_loops, injection: loop.injection, logical };
	});
</script>

<PageHeader
	title="Architecture"
	description="Validate a model configuration on the server and inspect exact tensor shapes and unique parameter counts. Counts come from the Rust parameter registry, not from this page."
/>

<div class="flex flex-wrap items-end gap-3">
	<fieldset class="flex items-center gap-3 text-sm">
		<legend class="sr-only">Configuration source</legend>
		<label class="flex items-center gap-1"><input type="radio" bind:group={mode} value="preset" /> Preset profile</label>
		<label class="flex items-center gap-1"><input type="radio" bind:group={mode} value="custom" /> Custom TOML</label>
	</fieldset>
	{#if mode === 'preset'}
		<label class="flex items-center gap-2 text-sm"
			>Profile
			<select bind:value={preset} class="bg-background rounded-md border px-2 py-1">
				{#each presets as name (name)}<option value={name}>{name}</option>{/each}
			</select></label
		>
		<Button size="sm" variant="outline" disabled={!profile.value} onclick={editPreset}>Edit as TOML</Button>
	{/if}
</div>

{#if mode === 'custom'}
	<Panel title="Configuration TOML" description="POST /models/configs/inspect validates the configuration and counts parameters">
		<form
			class="flex flex-col gap-2"
			onsubmit={(event) => {
				event.preventDefault();
				inspect.run(toml);
			}}
		>
			<label for="config-toml" class="sr-only">Model configuration TOML</label>
			<textarea id="config-toml" bind:value={toml} rows="14" spellcheck="false" class="bg-background rounded-md border p-2 font-mono text-xs"></textarea>
			<p class="text-muted-foreground text-xs">
				For the Loop family set <code>family = "loop"</code> and add a <code>[loop]</code> table with prelude, core and coda layers,
				<code>max_inference_loops</code>, <code>injection</code> and <code>train_loops</code> (see configs/micro-loop.toml).
			</p>
			<Button type="submit" class="w-fit" disabled={inspect.pending || toml.trim() === ''}>{inspect.pending ? 'Validating…' : 'Validate and inspect'}</Button>
		</form>
		{#if inspect.error}<Failure error={inspect.error} title="Configuration rejected" />{/if}
	</Panel>
{/if}

{#if mode === 'preset' && profile.error}<Failure error={profile.error} />{/if}

{#if current}
	<div class="grid gap-4 xl:grid-cols-3">
		<Panel title="Summary">
			<Kv>
				<KvItem term="Family">{label(current.family)}</KvItem>
				<KvItem term="Unique parameters"><span class="font-mono">{count(current.parameter_count)}</span></KvItem>
				<KvItem term="Trainable parameters"><span class="font-mono">{count(current.trainable_parameter_count)}</span></KvItem>
				<KvItem term="Context">{count(current.context_tokens)} tokens</KvItem>
				<KvItem term="Physical blocks">{current.physical_layers}</KvItem>
				<KvItem term="Max inference loops">{current.max_inference_loops ?? 'not recurrent'}</KvItem>
				<KvItem term="Config digest"><span class="font-mono text-xs break-all">{current.digest}</span></KvItem>
			</Kv>
		</Panel>
		{#if config}
			<Panel title="Attention and feed-forward" description="Derived from the configuration fields shown">
				<Kv>
					<KvItem term="Model width">{config.shape.d_model}</KvItem>
					<KvItem term="Query / KV heads">{config.shape.n_q_heads} / {config.shape.n_kv_heads} × {config.shape.d_head} dims</KvItem>
					{#if gqa}
						<KvItem term="Grouped-query attention"
							>{gqa.group === 1 ? 'off (multi-head)' : `${real(gqa.group, 3)} query heads per KV head`}</KvItem
						>
						<KvItem term="K/V projection weights">{count(gqa.kv)} (multi-head would need {count(gqa.mha)}; saves {count(gqa.saved)})</KvItem>
					{/if}
					<KvItem term="FFN">{config.shape.mlp.activation}, hidden {config.shape.mlp.hidden} ({real(config.shape.mlp.hidden / config.shape.d_model, 3)} × width)</KvItem>
					<KvItem term="Vocabulary">{count(config.shape.vocab_size)} tokens</KvItem>
					<KvItem term="Embeddings">{config.embeddings.tied ? 'tied: the output projection aliases token_embd (counted once)' : 'untied'}</KvItem>
				</Kv>
			</Panel>
		{/if}
		<Panel title="Parameters by role">
			<BarChart
				title="Unique parameters by role"
				categories={byRole.map(([role]) => role)}
				series={[{ name: 'parameters', values: byRole.map(([, value]) => value) }]}
				xName="role"
				yName="parameters"
				source="tensor registry"
				horizontal
				class="h-48"
			/>
		</Panel>
	</div>

	{#if blocks}
		<Panel title="Recurrent depth (Loop family)" description="Unique blocks are stored once; the core is applied R times per forward pass">
			<div class="flex flex-wrap items-stretch gap-2" role="img" aria-label={`Prelude blocks ${blocks.prelude.join(', ')}, core blocks ${blocks.core.join(', ')} repeated R times, coda blocks ${blocks.coda.join(', ')}`}>
				{#snippet block(id: number, tone: string)}
					<div class={['flex min-w-16 flex-col items-center justify-center rounded-md border px-3 py-2 font-mono text-xs', tone]}>block {id}</div>
				{/snippet}
				<div class="flex flex-col gap-1"><span class="text-muted-foreground text-xs">prelude</span><div class="flex gap-1">{#each blocks.prelude as id (id)}{@render block(id, 'bg-muted/40')}{/each}</div></div>
				<span class="self-center" aria-hidden="true">→</span>
				<div class="flex flex-col gap-1">
					<span class="text-muted-foreground text-xs">core, applied R times (shared weights)</span>
					<div class="border-info/50 flex gap-1 rounded-lg border-2 border-dashed p-1">{#each blocks.core as id (id)}{@render block(id, 'bg-info/10 border-info/40')}{/each}<span class="text-info self-center px-1 text-sm font-semibold">× R</span></div>
				</div>
				<span class="self-center" aria-hidden="true">→</span>
				<div class="flex flex-col gap-1"><span class="text-muted-foreground text-xs">coda</span><div class="flex gap-1">{#each blocks.coda as id (id)}{@render block(id, 'bg-muted/40')}{/each}</div></div>
			</div>
			<Kv>
				<KvItem term="Unique blocks">{blocks.prelude.length + blocks.core.length + blocks.coda.length}</KvItem>
				<KvItem term="Training depth"
					>{blocks.train != null ? `fixed R = ${blocks.train} (${blocks.logical(blocks.train)} logical layers)` : blocks.variable ? `sampled R ∈ [${blocks.variable.min}, ${blocks.variable.max}]` : 'not recorded'}</KvItem
				>
				<KvItem term="Inference bound">R ≤ {blocks.max} ({blocks.logical(blocks.max)} logical layers at the bound)</KvItem>
				<KvItem term="Input injection">{label(blocks.injection)}</KvItem>
			</Kv>
			<p class="text-muted-foreground text-xs">
				Logical depth = prelude + core × R + coda. More loops add compute, not parameters; whether quality improves beyond the trained
				depth is an experimental question, not a property of this setting.
			</p>
		</Panel>
	{/if}

	<div class="grid gap-4 xl:grid-cols-2">
		<Panel title="Parameters by block">
			<BarChart
				title="Unique parameters per block or top-level tensor"
				categories={allocation.map(([name]) => name)}
				series={[{ name: 'parameters', values: allocation.map(([, value]) => value) }]}
				xName="block"
				yName="parameters"
				source="tensor registry"
				horizontal
				class="h-80"
			/>
		</Panel>
		<Panel title="Tensors" description="Shapes as persisted ([out, in] for matrices)">
			<div class="max-h-96 overflow-auto rounded-md border">
				<table class="w-full font-mono text-xs">
					<caption class="sr-only">Tensor shapes</caption>
					<thead class="bg-muted/60 sticky top-0 text-left">
						<tr>
							<th scope="col" class="px-2 py-1 font-medium">Tensor</th>
							<th scope="col" class="px-2 py-1 font-medium">Shape</th>
							<th scope="col" class="px-2 py-1 text-right font-medium">Parameters</th>
							<th scope="col" class="px-2 py-1 font-medium">Aliases</th>
						</tr>
					</thead>
					<tbody>
						{#each current.tensors as tensor (tensor.name)}
							<tr class="border-t">
								<td class="px-2 py-0.5">{tensor.name}</td>
								<td class="px-2 py-0.5">[{tensor.shape.join(', ')}]</td>
								<td class="px-2 py-0.5 text-right tabular-nums">{count(tensor.parameter_count)}</td>
								<td class="px-2 py-0.5">{tensor.aliases.join(', ') || '—'}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</Panel>
	</div>
	<p class="text-muted-foreground text-xs">Background: spec §4.1–4.2.2, ADR-011 (model family), ADR-012 (components), ADR-013 (scaling ladder).</p>
{/if}
