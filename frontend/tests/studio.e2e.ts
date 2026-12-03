import { expect, test } from '@playwright/test';

// Every page the shell's navigation links to. Detail routes need a real id and
// are covered by a control-plane run.
const routes = [
	'/',
	'/jobs',
	'/energy',
	'/datasets',
	'/tokenizers',
	'/architecture',
	'/runs',
	'/checkpoints',
	'/experiments',
	'/lab',
	'/playground',
	'/interpretability',
	'/learning'
];

test('the Studio shell loads and hydrates without page errors', async ({ page }) => {
	const pageErrors: string[] = [];
	page.on('pageerror', (error) => pageErrors.push(error.message));

	const response = await page.goto('/');

	expect(response?.status()).toBe(200);
	// The toaster is mounted by the root layout's client bundle, so its region
	// exists only once the shell has hydrated.
	await expect(page.getByRole('region', { name: 'Notifications alt+T' })).toBeAttached();
	expect(pageErrors).toEqual([]);
});

for (const route of routes) {
	test(`${route} renders inside the shell without page errors`, async ({ page }) => {
		const pageErrors: string[] = [];
		page.on('pageerror', (error) => pageErrors.push(error.message));

		const response = await page.goto(route);

		expect(response?.status()).toBe(200);
		// The root layout's main landmark; SvelteKit's own 404 renders without it.
		await expect(page.getByRole('main')).toBeAttached();
		expect(pageErrors).toEqual([]);
	});
}
