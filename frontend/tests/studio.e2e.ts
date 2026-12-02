import { expect, test } from '@playwright/test';

test('the Studio shell loads and hydrates without page errors', async ({ page }) => {
	const pageErrors: string[] = [];
	page.on('pageerror', (error) => pageErrors.push(error.message));

	const response = await page.goto('/');
	// The toaster is mounted by the root layout's client bundle, so its region
	// exists only once the shell has hydrated.
	await expect(page.getByRole('region', { name: 'Notifications alt+T' })).toBeAttached();
	expect(pageErrors).toEqual([]);
});
