import { defineConfig } from 'vitest/config';
import tailwindcss from '@tailwindcss/vite';
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';

// Development only: forward /api to a loopback `lillm serve`. The control plane
// rejects foreign Host and Origin headers, so the proxy presents itself as the
// API origin. Production assets are served same-origin by Axum (`--studio`).
// Bun provides `process`; this file is type-checked without Node type packages.
declare const process: { readonly env: Readonly<Record<string, string | undefined>> };
const api = process.env.LILLM_API ?? 'http://127.0.0.1:8080';

export default defineConfig({
	plugins: [
		tailwindcss(),
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in Svelte 6.
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			// Axum returns index.html for extensionless Studio routes, so the SPA
			// shell is the fallback and no page is prerendered.
			adapter: adapter({ fallback: 'index.html', strict: true })
		})
	],
	server: {
		// Bind all interfaces (0.0.0.0) so the dev server is reachable from other
		// machines on the LAN. Host-header validation is off: LAN clients arrive by
		// address or mDNS name, neither of which can be allow-listed in advance.
		host: true,
		allowedHosts: true,
		proxy: {
			'/api': {
				target: api,
				changeOrigin: true,
				// Present the API's own origin; mutations from the dev server are otherwise refused.
				headers: { origin: api }
			}
		}
	},
	build: {
		chunkSizeWarningLimit: 900
	},
	test: {
		expect: { requireAssertions: true },
		environment: 'node',
		include: ['src/**/*.{test,spec}.ts']
	}
});
