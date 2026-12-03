/**
 * Serialise a decoded model configuration (nested objects of scalars and scalar
 * arrays) back into TOML so a preset can be edited and re-validated by the server.
 * The server parses and validates the result; this writer only formats.
 */
import { isJsonObject } from './json.js';

const scalar = (value: unknown): string | null => {
	if (typeof value === 'string') return JSON.stringify(value);
	if (typeof value === 'boolean') return String(value);
	// JSON loses the integer/float distinction; serde accepts integers for float fields,
	// so integral values are written as TOML integers and the rest as floats.
	if (typeof value === 'number') return Number.isFinite(value) ? String(value) : null;
	if (Array.isArray(value)) {
		const items = value.map(scalar);
		return items.every((item) => item !== null) ? `[${items.join(', ')}]` : null;
	}
	return null;
};

export const toToml = (value: unknown): string => {
	const lines: string[] = [];
	const table = (object: { readonly [key: string]: unknown }, path: string[]) => {
		const nested: Array<[string, { readonly [key: string]: unknown }]> = [];
		const body: string[] = [];
		for (const [key, entry] of Object.entries(object)) {
			if (entry === null || entry === undefined) continue;
			if (isJsonObject(entry)) nested.push([key, entry]);
			else {
				const text = scalar(entry);
				if (text !== null) body.push(`${key} = ${text}`);
			}
		}
		if (path.length > 0 && (body.length > 0 || nested.length === 0)) lines.push('', `[${path.join('.')}]`);
		lines.push(...body);
		for (const [key, entry] of nested) table(entry, [...path, key]);
	};
	if (isJsonObject(value)) table(value, []);
	return `${lines.join('\n').trim()}\n`;
};
