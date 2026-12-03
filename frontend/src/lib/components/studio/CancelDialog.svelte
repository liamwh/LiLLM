<!--
	Cancellation with an explicit confirmation and a recorded reason. Cancellation is a
	request: the worker stops at its next safe point and the job state reports it.
-->
<script lang="ts">
	import * as AlertDialog from '#lib/components/ui/alert-dialog/index.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import { Input } from '#lib/components/ui/input/index.js';
	import { Label } from '#lib/components/ui/label/index.js';
	import type { Action } from '#lib/api/remote.svelte.js';
	import Failure from './Failure.svelte';

	let { what, cancel }: { what: string; cancel: Action<string, unknown> } = $props();
	let open = $state(false);
	let reason = $state('Requested by local operator in Studio');
	const id = $props.id();
	const valid = $derived(reason.trim().length > 0 && reason.length <= 256);

	const confirm = async () => {
		if (await cancel.run(reason.trim())) open = false;
	};
</script>

<AlertDialog.Root bind:open>
	<AlertDialog.Trigger>
		{#snippet child({ props })}
			<Button {...props} variant="destructive" size="sm">Cancel {what}</Button>
		{/snippet}
	</AlertDialog.Trigger>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>Cancel this {what}?</AlertDialog.Title>
			<AlertDialog.Description>
				The worker stops at its next safe point. Completed checkpoints and recorded events are kept, and
				electricity already used stays charged.
			</AlertDialog.Description>
		</AlertDialog.Header>
		<div class="space-y-1.5">
			<Label for={id}>Reason (1–256 characters, recorded with the request)</Label>
			<Input id={id} bind:value={reason} maxlength={256} aria-invalid={!valid} />
		</div>
		{#if cancel.error}<Failure error={cancel.error} title="Cancellation was refused" />{/if}
		<AlertDialog.Footer>
			<AlertDialog.Cancel>Keep running</AlertDialog.Cancel>
			<Button variant="destructive" disabled={!valid || cancel.pending} onclick={confirm}>
				{cancel.pending ? 'Requesting…' : `Request cancellation`}
			</Button>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
