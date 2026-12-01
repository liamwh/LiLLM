//! Pinned upstream dataset descriptions.
//!
//! # TinyStories (spec §3.1, ADR-014)
//!
//! The repository `roneneldan/TinyStories` is pinned to the immutable commit
//! [`TINYSTORIES_REVISION`]. All facts below were read from the Hub metadata
//! API on 2026-11-30 with `curl` (no dataset content was downloaded):
//!
//! | File | Bytes | LFS sha256 |
//! |---|---:|---|
//! | `TinyStories-train.txt` | 1 924 281 556 | `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f` |
//! | `TinyStories-valid.txt` | 19 447 282 | `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4` |
//! | `TinyStoriesV2-GPT4-train.txt` | 2 227 753 162 | `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443` |
//! | `TinyStoriesV2-GPT4-valid.txt` | 22 502 601 | `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` |
//!
//! Sources: `GET https://huggingface.co/api/datasets/roneneldan/TinyStories`
//! (`sha`, tags, `cardData.license`), `GET .../tree/<rev>?recursive=true` (sizes and
//! LFS oids) and `POST .../paths-info/<rev>` (same oids, plus xet hashes).
//!
//! * **Licence:** the dataset card front-matter declares `license: cdla-sharing-1.0`
//!   (Community Data License Agreement – Sharing, Version 1.0), see
//!   <https://cdla.dev/sharing-1-0/>. The card states the stories were generated
//!   synthetically by GPT-3.5 and GPT-4.
//! * **Last modified** at the pinned revision: 2024-08-12.
//! * **Hub dataset viewer** (metadata only): 2 119 719 train rows and 21 990
//!   validation rows in the auto-converted Parquet copy.
//! * **Record separator:** the upstream card and the paper do not describe the
//!   record separator of the `.txt` files. The importer assumes the widely
//!   documented TinyStories layout (stories separated by a `<|endoftext|>` line),
//!   verifies the assumption at import time and records the outcome in the
//!   manifest notes; a file without any separator is rejected as an unexpected
//!   format.
//! * **`hf-hub` 1.0.0 note:** the Hub `paths-info`/`tree` JSON spells the LFS
//!   object id `oid`, while the crate's `BlobLfsInfo` expects `sha256`, so
//!   `HubFileInfo::lfs_sha256` is `None` against the real Hub. Integrity therefore
//!   rests on the SHA-256 computed over the downloaded bytes versus the pinned
//!   constants above, with the Hub-reported size as a pre-download check.

use serde::{Deserialize, Serialize};

use super::Split;

/// Hugging Face Hub base endpoint.
pub const HF_ENDPOINT: &str = "https://huggingface.co";

/// TinyStories dataset repository id on the Hub.
pub const TINYSTORIES_REPO: &str = "roneneldan/TinyStories";

/// Human-readable URL of the dataset page.
pub const TINYSTORIES_URL: &str = "https://huggingface.co/datasets/roneneldan/TinyStories";

/// Immutable commit the import is pinned to.
pub const TINYSTORIES_REVISION: &str = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64";

/// Licence identifier from the dataset card front-matter.
pub const TINYSTORIES_LICENCE: &str = "cdla-sharing-1.0";

/// URL of the licence text.
pub const TINYSTORIES_LICENCE_URL: &str = "https://cdla.dev/sharing-1-0/";

/// Date on which the pinned metadata was last checked against the Hub.
pub const TINYSTORIES_METADATA_CHECKED: &str = "2026-11-30";

/// The two TinyStories text variants published in the repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TinyStoriesVariant {
    /// Original mixed GPT-3.5/GPT-4 release (`TinyStories-*.txt`).
    V1,
    /// GPT-4 only release (`TinyStoriesV2-GPT4-*.txt`).
    V2Gpt4,
}

/// A single pinned upstream file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedFile {
    /// Path inside the Hub repository.
    pub path: String,
    /// Exact size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the file content (the Hub's LFS oid).
    pub sha256: String,
}

fn pinned((path, bytes, sha256): (&str, u64, &str)) -> PinnedFile {
    PinnedFile {
        path: path.to_owned(),
        bytes,
        sha256: sha256.to_owned(),
    }
}

const TINYSTORIES_FILES: [(&str, u64, &str); 4] = [
    (
        "TinyStories-train.txt",
        1_924_281_556,
        "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f",
    ),
    (
        "TinyStories-valid.txt",
        19_447_282,
        "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4",
    ),
    (
        "TinyStoriesV2-GPT4-train.txt",
        2_227_753_162,
        "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
    ),
    (
        "TinyStoriesV2-GPT4-valid.txt",
        22_502_601,
        "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
    ),
];

impl TinyStoriesVariant {
    /// Both variants.
    pub const ALL: [TinyStoriesVariant; 2] = [Self::V1, Self::V2Gpt4];

    /// Total pinned raw bytes, counting the shared validation/test file once.
    pub const fn raw_bytes(self) -> u64 {
        let train = match self {
            Self::V1 => 0,
            Self::V2Gpt4 => 2,
        };
        TINYSTORIES_FILES[train].1 + TINYSTORIES_FILES[train + 1].1
    }

    /// The pinned training text file.
    pub fn train_file(self) -> PinnedFile {
        pinned(
            TINYSTORIES_FILES[match self {
                Self::V1 => 0,
                Self::V2Gpt4 => 2,
            }],
        )
    }

    /// The pinned held-out text file.
    pub fn validation_file(self) -> PinnedFile {
        pinned(
            TINYSTORIES_FILES[match self {
                Self::V1 => 1,
                Self::V2Gpt4 => 3,
            }],
        )
    }

    /// Split assignment of the variant's files (train, then the held-out file
    /// that yields both the validation and the final test split).
    pub fn split_files(self) -> [(Split, PinnedFile); 2] {
        [
            (Split::Train, self.train_file()),
            (Split::Validation, self.validation_file()),
        ]
    }

    /// Content-derived dataset directory id (`tinystories-<rev8>` for V1).
    pub fn dataset_id(self) -> String {
        let rev8 = &TINYSTORIES_REVISION[..8];
        match self {
            Self::V1 => format!("tinystories-{rev8}"),
            Self::V2Gpt4 => format!("tinystories-gpt4-{rev8}"),
        }
    }
}

/// Everything the import needs about a TinyStories variant, gathered in one place
/// so that tests can substitute small synthetic files with their own digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TinyStoriesPinned {
    /// Dataset directory id.
    pub dataset_id: String,
    /// Repository id (`owner/name`).
    pub repo_id: String,
    /// Immutable commit.
    pub revision: String,
    /// Page URL recorded in the manifest.
    pub url: String,
    /// Licence identifier recorded in the manifest.
    pub licence: String,
    /// Licence URL recorded in the manifest.
    pub licence_url: String,
    /// Pinned files in split order.
    pub files: [(Split, PinnedFile); 2],
}

impl TinyStoriesPinned {
    /// The production description of a variant.
    pub fn production(variant: TinyStoriesVariant) -> Self {
        Self {
            dataset_id: variant.dataset_id(),
            repo_id: TINYSTORIES_REPO.to_string(),
            revision: TINYSTORIES_REVISION.to_string(),
            url: TINYSTORIES_URL.to_string(),
            licence: TINYSTORIES_LICENCE.to_string(),
            licence_url: TINYSTORIES_LICENCE_URL.to_string(),
            files: variant.split_files(),
        }
    }
}
