<script lang="ts">
	import { resolve } from '$app/paths';
	import * as api from '#lib/api/endpoints.js';
	import { InputError } from '#lib/api/errors.js';
	import { action, remote } from '#lib/api/remote.svelte.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import Failure from '#lib/components/studio/Failure.svelte';
	import Id from '#lib/components/studio/Id.svelte';
	import Kv from '#lib/components/studio/Kv.svelte';
	import KvItem from '#lib/components/studio/KvItem.svelte';
	import LineChart from '#lib/components/studio/LineChart.svelte';
	import PageHeader from '#lib/components/studio/PageHeader.svelte';
	import Panel from '#lib/components/studio/Panel.svelte';
	import RemoteView from '#lib/components/studio/RemoteView.svelte';
	import { eur, joules, label, millis, tariff, utc, watts } from '#lib/format.js';
	import { parseEurToMicro, useStudio } from '#lib/studio.svelte.js';
	import { Effect } from 'effect';

	const studio = useStudio();
	const energy = $derived(studio.energy.value);
	const owner = $derived(energy?.owner_controls_enabled ?? false);

	const LIMIT = 100;
	let cursors = $state<number[]>([0]);
	const after = $derived(cursors.at(-1) ?? 0);
	const ledger = remote(() => api.ledger(after, LIMIT), { intervalMs: 10000 });

	const cumulative = $derived.by(() => {
		let total = 0;
		const points: Array<readonly [number, number]> = [];
		for (const item of ledger.value?.items ?? []) {
			if (item.reason !== 'charge' && item.reason !== 'owner_external' && item.reason !== 'correction') continue;
			total += item.cost_micro_eur;
			points.push([Date.parse(item.end_utc) / 1000, total / 1_000_000]);
		}
		return points;
	});

	// Approval (owner)
	let sourceKind = $state<'conservative_bound' | 'wall_meter_feed'>('conservative_bound');
	let tariffEur = $state('');
	let boundWatts = $state('');
	let validFrom = $state(new Date().toISOString().slice(0, 16));
	let validUntil = $state(new Date(Date.now() + 30 * 86400_000).toISOString().slice(0, 16));
	let provenance = $state('');
	let confirmApproval = $state(false);
	const approve = action(
		(_: void) => {
			const tariffMicro = parseEurToMicro(tariffEur);
			if (tariffMicro === null) return Effect.fail(new InputError({ field: 'Tariff', message: 'Use a positive EUR/kWh amount with at most six decimals.' }));
			const bound = boundWatts.trim() === '' ? null : Math.round(Number(boundWatts) * 1000);
			if (sourceKind === 'conservative_bound' && (bound === null || !Number.isSafeInteger(bound) || bound <= 0))
				return Effect.fail(new InputError({ field: 'Power bound', message: 'A conservative bound needs a positive whole-host power bound in watts.' }));
			if (!provenance.trim()) return Effect.fail(new InputError({ field: 'Provenance', message: 'Describe where the tariff and bound come from.' }));
			const from = new Date(`${validFrom}Z`);
			const until = new Date(`${validUntil}Z`);
			if (!(until > from)) return Effect.fail(new InputError({ field: 'Validity', message: 'The end must be after the start.' }));
			return api.approve({
				source_kind: sourceKind,
				tariff_micro_eur_per_kwh: tariffMicro,
				bound_watts_milli: bound,
				valid_from: from.toISOString(),
				valid_until: until.toISOString(),
				allow_reserve: false,
				provenance: { note: provenance.trim(), entered_via: 'studio' }
			});
		},
		() => {
			confirmApproval = false;
			studio.energy.refresh();
			studio.capabilities.refresh();
		}
	);

	// Reserve release (owner)
	let releaseEur = $state('');
	let releaseReason = $state('');
	let releaseConfirm = $state(false);
	const release = action(
		(_: void) => {
			const amount = parseEurToMicro(releaseEur);
			if (amount === null) return Effect.fail(new InputError({ field: 'Amount', message: 'Use a positive EUR amount with at most six decimals.' }));
			if (!releaseReason.trim() || releaseReason.length > 1024)
				return Effect.fail(new InputError({ field: 'Reason', message: 'A rationale of 1–1024 characters is required.' }));
			return api.releaseReserve({ amount_micro_eur: amount, reason: releaseReason.trim(), confirm: releaseConfirm });
		},
		() => {
			releaseConfirm = false;
			studio.energy.refresh();
			ledger.refresh();
		}
	);
</script>

<PageHeader
	title="Energy"
	description="The fail-closed electricity ledger that gates every job. Actual charges, estimates and conservative bounds are labelled per entry; the server enforces all limits."
/>

<div class="grid gap-4 xl:grid-cols-2">
	<Panel title="Budget">
		{#if energy}
			<Kv>
				<KvItem term="Project cap"><span class="font-mono">{eur(energy.cap_micro_eur)}</span></KvItem>
				<KvItem term="Planned"><span class="font-mono">{eur(energy.planned_micro_eur)}</span></KvItem>
				<KvItem term="Locked reserve"><span class="font-mono">{eur(energy.locked_reserve_micro_eur)}</span></KvItem>
				<KvItem term="Charged"><span class="font-mono">{eur(energy.charged_micro_eur)}</span></KvItem>
				<KvItem term="Held by reservations"><span class="font-mono">{eur(energy.held_micro_eur)}</span></KvItem>
				<KvItem term="Remaining (unheld)"><span class="font-mono font-semibold">{eur(energy.budget_remaining_micro_eur)}</span></KvItem>
				<KvItem term="Pending reconciliation"
					><span class={energy.pending_unreconciled > 0 ? 'text-warning' : ''}>{energy.pending_unreconciled} entries</span></KvItem
				>
				<KvItem term="Ledger revision">{energy.revision}{energy.migration_blocked ? ' · migration blocked' : ''}</KvItem>
			</Kv>
			{#if energy.migration_blocked || energy.pending_unreconciled > 0}
				<p class="text-warning text-sm">New work is refused until pending entries are reconciled and migration is unblocked.</p>
			{/if}
			{#if energy.is_fixture}<p class="text-warning text-sm">Fixture ledger: entries are test accounting, not household electricity.</p>{/if}
		{:else if studio.energy.error}
			<Failure error={studio.energy.error} />
		{:else}<p class="text-muted-foreground text-sm">Loading…</p>{/if}
	</Panel>

	<Panel title="Measurement approval" description="The active source, tariff and bound used to charge work">
		{#if energy?.approval}
			{@const approval = energy.approval}
			<Kv>
				<KvItem term="Source">{label(approval.source_kind)}{approval.is_fixture ? ' (fixture)' : ''}</KvItem>
				<KvItem term="Tariff">{tariff(approval.tariff_micro_eur_per_kwh)}</KvItem>
				<KvItem term="Power bound">{approval.bound_watts_milli == null ? 'none (metered)' : watts(approval.bound_watts_milli)}</KvItem>
				<KvItem term="Valid">{utc(approval.valid_from)} → {utc(approval.valid_until)}</KvItem>
				<KvItem term="Reserve use">{approval.allow_reserve ? 'allowed' : 'not allowed'}</KvItem>
				<KvItem term="Approval ID"><Id id={approval.id} /></KvItem>
			</Kv>
			{#if approval.source_kind === 'conservative_bound'}
				<p class="text-muted-foreground text-xs">Charges under a conservative bound are upper estimates (bound × elapsed time × tariff), not wall-meter measurements.</p>
			{/if}
		{:else if energy}
			<p class="text-warning text-sm">No active approval: the server admits no new job. An owner records one below or with the CLI.</p>
		{/if}
	</Panel>
</div>

<Panel title="Ledger" description="Append-only entries in sequence order">
	{#snippet actions()}
		{#if owner}
			<a class="text-xs underline" href={api.ledgerCsvUrl} download>Download audit CSV</a>
		{:else}
			<span class="text-muted-foreground text-xs" title="Owner access is not configured on this server">CSV export needs owner access (serve with --owner)</span>
		{/if}
	{/snippet}
	<RemoteView remote={ledger} what="ledger">
		{#snippet children(page)}
			{#if cumulative.length > 1}
				<LineChart
					title="Cumulative charged cost (this page)"
					series={[{ name: 'charged', points: cumulative }]}
					xName="entry end time (Unix s, UTC)"
					yName="cost (EUR)"
					source="charge, correction and owner external entries on this ledger page"
					class="h-48"
				/>
			{/if}
			{#if page.items.length === 0}
				<p class="text-muted-foreground text-sm">No ledger entries{after > 0 ? ' after this cursor' : ''}.</p>
			{:else}
				<div class="max-h-[32rem] overflow-auto rounded-md border">
					<table class="w-full text-xs">
						<caption class="sr-only">Ledger entries</caption>
						<thead class="bg-muted/60 sticky top-0 text-left">
							<tr>
								<th scope="col" class="px-2 py-1 font-medium">Seq</th>
								<th scope="col" class="px-2 py-1 font-medium">Reason</th>
								<th scope="col" class="px-2 py-1 text-right font-medium">Cost</th>
								<th scope="col" class="px-2 py-1 text-right font-medium">Energy</th>
								<th scope="col" class="px-2 py-1 font-medium">Kind</th>
								<th scope="col" class="px-2 py-1 font-medium">Source</th>
								<th scope="col" class="px-2 py-1 font-medium">Duration</th>
								<th scope="col" class="px-2 py-1 font-medium">Job / run</th>
								<th scope="col" class="px-2 py-1 font-medium">Reconciliation</th>
								<th scope="col" class="px-2 py-1 font-medium">End (UTC)</th>
							</tr>
						</thead>
						<tbody>
							{#each page.items as item (item.id)}
								<tr class="border-t">
									<td class="px-2 py-1 font-mono tabular-nums">{item.sequence}</td>
									<td class="px-2 py-1">{label(item.reason)}</td>
									<td class="px-2 py-1 text-right font-mono">{eur(item.cost_micro_eur)}</td>
									<td class="px-2 py-1 text-right font-mono">{item.energy_joules == null ? '—' : joules(item.energy_joules)}</td>
									<td class="px-2 py-1">{item.fixture ? 'fixture' : item.is_bound ? 'bound (upper estimate)' : item.is_estimate ? 'estimate' : 'measured'}</td>
									<td class="px-2 py-1">{item.source_kind ? label(item.source_kind) : '—'}</td>
									<td class="px-2 py-1">{millis(item.elapsed_ms)}</td>
									<td class="px-2 py-1">
										{#if item.job_id}<Id id={item.job_id} href={resolve('/jobs/[id]', { id: item.job_id })} />{/if}
										{#if item.run_id}<Id id={item.run_id} href={resolve('/runs/[id]', { id: item.run_id })} />{/if}
									</td>
									<td class={['px-2 py-1', item.reconciliation_status === 'pending' && 'text-warning']}>{item.reconciliation_status}</td>
									<td class="px-2 py-1 whitespace-nowrap">{utc(item.end_utc)}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
			<nav aria-label="Ledger pages" class="flex gap-2">
				<Button size="sm" variant="outline" disabled={cursors.length === 1} onclick={() => (cursors = cursors.slice(0, -1))}>Previous</Button>
				<Button
					size="sm"
					variant="outline"
					disabled={page.items.length < LIMIT || page.next_after == null}
					onclick={() => page.next_after != null && (cursors = [...cursors, page.next_after])}>Next</Button
				>
			</nav>
		{/snippet}
	</RemoteView>
</Panel>

<div class="grid gap-4 xl:grid-cols-2">
	<Panel title="Record a measurement approval" description="Owner only. Applies to every later admission.">
		{#if !owner}
			<p class="text-muted-foreground text-sm">Owner controls are disabled on this server. Restart <code class="font-mono">lillm serve</code> with <code class="font-mono">--owner &lt;identity&gt;</code> to record approvals here.</p>
		{:else}
			<form
				class="grid gap-3 text-sm sm:grid-cols-2"
				onsubmit={(event) => {
					event.preventDefault();
					if (confirmApproval) approve.run();
				}}
			>
				<label class="space-y-1"><span class="font-medium">Source</span>
					<select bind:value={sourceKind} class="bg-background w-full rounded-md border px-2 py-1">
						<option value="conservative_bound">Conservative bound (upper estimate)</option>
						<option value="wall_meter_feed">Wall meter feed (measured)</option>
					</select></label
				>
				<label class="space-y-1"><span class="font-medium">Tariff (EUR/kWh)</span>
					<input bind:value={tariffEur} inputmode="decimal" required class="bg-background w-full rounded-md border px-2 py-1" /></label
				>
				<label class="space-y-1"><span class="font-medium">Whole-host power bound (W)</span>
					<input bind:value={boundWatts} inputmode="decimal" disabled={sourceKind !== 'conservative_bound'} class="bg-background w-full rounded-md border px-2 py-1" /></label
				>
				<span></span>
				<label class="space-y-1"><span class="font-medium">Valid from (UTC)</span>
					<input type="datetime-local" bind:value={validFrom} class="bg-background w-full rounded-md border px-2 py-1" /></label
				>
				<label class="space-y-1"><span class="font-medium">Valid until (UTC)</span>
					<input type="datetime-local" bind:value={validUntil} class="bg-background w-full rounded-md border px-2 py-1" /></label
				>
				<label class="space-y-1 sm:col-span-2"><span class="font-medium">Provenance (tariff source, bound rationale)</span>
					<textarea bind:value={provenance} rows="2" class="bg-background w-full rounded-md border px-2 py-1"></textarea></label
				>
				<label class="flex items-start gap-2 sm:col-span-2"
					><input type="checkbox" bind:checked={confirmApproval} class="mt-1" />
					<span>I am the owner and approve charging new work against these terms. Reserve use stays disallowed.</span></label
				>
				<Button type="submit" class="w-fit" disabled={!confirmApproval || approve.pending}>{approve.pending ? 'Recording…' : 'Record approval'}</Button>
				{#if approve.result}<p role="status" class="text-success text-sm sm:col-span-2">Approval {approve.result.id.slice(0, 8)} recorded.</p>{/if}
				{#if approve.error}<div class="sm:col-span-2"><Failure error={approve.error} title="Approval was not recorded" /></div>{/if}
			</form>
		{/if}
	</Panel>

	<Panel title="Release locked reserve" description="Owner only and irreversible. Moves money from the EUR 3 reserve into the plannable budget.">
		{#if !owner}
			<p class="text-muted-foreground text-sm">Owner controls are disabled on this server.</p>
		{:else}
			<form
				class="grid gap-3 text-sm"
				onsubmit={(event) => {
					event.preventDefault();
					if (releaseConfirm) release.run();
				}}
			>
				<label class="space-y-1"><span class="font-medium">Amount (EUR)</span>
					<input bind:value={releaseEur} inputmode="decimal" required class="bg-background w-full rounded-md border px-2 py-1" /></label
				>
				{#if energy}<p class="text-muted-foreground text-xs">Locked reserve now: {eur(energy.locked_reserve_micro_eur)}</p>{/if}
				<label class="space-y-1"><span class="font-medium">Rationale (recorded in the audit log)</span>
					<textarea bind:value={releaseReason} rows="2" maxlength={1024} class="bg-background w-full rounded-md border px-2 py-1"></textarea></label
				>
				<label class="flex items-start gap-2"
					><input type="checkbox" bind:checked={releaseConfirm} class="mt-1" />
					<span>I confirm this permanent release of reserve funds.</span></label
				>
				<Button type="submit" variant="destructive" class="w-fit" disabled={!releaseConfirm || release.pending}>Release reserve</Button>
				{#if release.result}<p role="status" class="text-sm">Released {eur(release.result.amount_micro_eur)}.</p>{/if}
				{#if release.error}<Failure error={release.error} title="Release was refused" />{/if}
			</form>
		{/if}
	</Panel>
</div>
