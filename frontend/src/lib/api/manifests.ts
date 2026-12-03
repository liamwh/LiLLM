/**
 * Decoders for the registry manifests the API returns as schemaless `manifest_json`
 * (lillm-data `CorpusManifest`, tokenizer `manifest.json`). Only the fields the Studio
 * displays are decoded; a manifest that does not match is reported, never guessed.
 */
import { Schema } from 'effect';
import { Count, Sha256, SplitName } from './contract.js';

const Digest = Schema.Struct({ bytes: Count, sha256: Sha256 });

export const ScanStats = Schema.Struct({
	invalid_utf8: Count,
	malformed: Count,
	empty: Count,
	duplicates: Count,
	leakage: Count
});

export const CorpusSplit = Schema.Struct({
	split: SplitName,
	raw: Digest,
	raw_format: Schema.String,
	index: Digest,
	documents: Count,
	documents_sha256: Sha256,
	text_bytes: Count,
	/** Document counts by UTF-8 byte length: 1–16, 17–32, …, 4097–8192, > 8192. */
	text_length_bins: Schema.Array(Count),
	excluded: ScanStats
});
export type CorpusSplit = typeof CorpusSplit.Type;

export const CorpusManifest = Schema.Struct({
	format: Schema.String,
	dataset_id: Schema.String,
	provenance: Schema.Struct({
		source: Schema.String,
		url: Schema.optional(Schema.NullOr(Schema.String)),
		revision: Schema.optional(Schema.NullOr(Schema.String)),
		licence: Schema.optional(Schema.NullOr(Schema.String)),
		licence_url: Schema.optional(Schema.NullOr(Schema.String)),
		retrieved_at: Schema.optional(Schema.NullOr(Schema.String))
	}),
	preprocessing: Schema.String,
	holdout: Schema.Struct({ kind: Schema.String }),
	splits: Schema.Array(CorpusSplit)
});
export type CorpusManifest = typeof CorpusManifest.Type;

/** Registry rows wrap the corpus as `{ corpus: … }` in some versions; accept both. */
export const DatasetManifest = Schema.Union([CorpusManifest, Schema.Struct({ corpus: CorpusManifest })]);

export const lengthBinLabels = Array.from({ length: 11 }, (_, bin) =>
	bin === 0 ? '1–16 B' : bin === 10 ? '> 8192 B' : `${2 ** (bin + 3) + 1}–${2 ** (bin + 4)} B`
);

export const TokenizerManifest = Schema.Struct({
	format: Schema.String,
	tokenizer_json_sha256: Sha256,
	vocab_size: Count,
	merge_count: Count,
	profile: Schema.String,
	pretokenizer_regex: Schema.String,
	byte_ids: Schema.String,
	special_tokens: Schema.Record(Schema.String, Schema.String),
	source_dataset: Schema.optional(Schema.NullOr(Schema.Struct({ id: Schema.String, hash: Schema.String }))),
	trained_at: Schema.optional(Schema.NullOr(Schema.String))
});
export type TokenizerManifest = typeof TokenizerManifest.Type;

/** Recurrence facts of a registered model configuration (`ConfigView.config_json`). */
export const ModelFacts = Schema.Struct({
	family: Schema.String,
	shape: Schema.Struct({ context_length: Count, n_q_heads: Count, n_layers: Count }),
	loop: Schema.optional(
		Schema.NullOr(
			Schema.Struct({
				prelude_layers: Count,
				core_layers: Count,
				coda_layers: Count,
				max_inference_loops: Count,
				train_loops: Schema.optional(Schema.NullOr(Count)),
				variable_loops: Schema.optional(Schema.NullOr(Schema.Struct({ min: Count, max: Count })))
			})
		)
	)
});
export type ModelFacts = typeof ModelFacts.Type;
