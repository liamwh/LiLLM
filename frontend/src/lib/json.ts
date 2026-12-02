/**
 * Canonical guard for traversing schemaless JSON (`*_json` registry blobs and the
 * OpenAPI document itself). Typed API payloads are decoded with Effect Schema instead.
 */
export const isJsonObject = (value: unknown): value is { readonly [key: string]: unknown } =>
	typeof value === 'object' && value !== null && !Array.isArray(value);
