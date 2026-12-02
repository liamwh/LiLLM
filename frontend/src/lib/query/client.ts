/**
 * The Studio's single TanStack Query client.
 *
 * TanStack Query owns caching, deduplication and staleness. The Effect service
 * (`#lib/api`) owns transport, abort, decoding and retry with backoff, so
 * queries and mutations never retry on their own: a failure surfaces once, after
 * the service has exhausted its own policy.
 */
import { QueryClient } from '@tanstack/svelte-query';

export const createStudioQueryClient = (): QueryClient =>
	new QueryClient({
		defaultOptions: {
			queries: { retry: false },
			mutations: { retry: false }
		}
	});
