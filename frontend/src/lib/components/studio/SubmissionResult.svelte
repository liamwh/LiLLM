<!-- Outcome of a job submission: the accepted job link, or the refusal and how to unblock it. -->
<script lang="ts">
	import { resolve } from '$app/paths';
	import { Button } from '#lib/components/ui/button/index.js';
	import type { JobSubmission } from '#lib/jobs.svelte.js';
	import { label } from '#lib/format.js';
	import Failure from './Failure.svelte';
	import Id from './Id.svelte';

	let { submission }: { submission: JobSubmission } = $props();
</script>

{#if submission.action.result}
	<div role="status" class="flex flex-wrap items-center gap-2 text-sm">
		<span>
			Accepted as job <Id id={submission.action.result.id} href={resolve('/jobs/[id]', { id: submission.action.result.id })} />
			({label(submission.action.result.status)}).
		</span>
		<Button size="sm" variant="outline" onclick={() => submission.reset()}>Submit another</Button>
	</div>
{/if}
{#if submission.action.error}
	<Failure error={submission.action.error} title="The job was not admitted" />
{/if}
