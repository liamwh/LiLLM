use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use lillm_inference::bundle::VerifiedBundle;
use lillm_registry::ExportRecord;
use lillm_train::config::Sha256Digest;
use lillm_train::worker::WorkerError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::super::source::{Source, read_metadata};
use super::super::{JobResult, invalid};
use super::{Target, probes::Selection};

const MANIFEST: &str = "manifest.json";
const COMPANIONS: [&str; 4] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_manifest.json",
    "generation_config.json",
];
const MODEL_CARD: &str = "README.md";
const CANONICAL_WEIGHTS: &str = "model.safetensors";

pub(super) enum Build {
    New { scratch: Scratch, path: PathBuf },
    Recover { path: PathBuf },
}

/// Private sibling staging on the target filesystem. It never contains an
/// export visible to the registry until the strict publication transaction.
pub(super) struct Scratch {
    path: PathBuf,
}

impl Scratch {
    pub fn new(root: &Path, attempt: Uuid) -> io::Result<Self> {
        let path = root.join(format!(".attempt-{attempt}"));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self { path })
    }

    pub fn canonical(&self) -> PathBuf {
        self.path.join("canonical")
    }

    pub fn output(&self) -> PathBuf {
        self.path.join("output")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.path) {
            tracing::error!(path = %self.path.display(), %error, "could not clean up private export staging");
        }
    }
}

pub(super) fn export_root(home: &Path) -> io::Result<PathBuf> {
    let path = home.join("exports");
    match fs::create_dir(&path) {
        Ok(()) => File::open(home)?.sync_all()?,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => require_dir(&path)?,
        Err(error) => return Err(error),
    }
    Ok(path)
}

pub(super) fn exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

pub(super) fn move_companions(source: &Path, target: &Path) -> io::Result<()> {
    for name in COMPANIONS {
        fs::rename(source.join(name), target.join(name))?;
    }
    Ok(())
}

pub(super) fn install(staged: Option<&Path>, destination: &Path) -> io::Result<()> {
    if let Some(staged) = staged {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, staged, CWD, destination, RenameFlags::NOREPLACE)
            .map_err(io::Error::from)?;
        File::open(parent(staged)?)?.sync_all()?;
    } else {
        require_dir(destination)?;
    }
    File::open(parent(destination)?)?.sync_all()
}

fn parent(path: &Path) -> io::Result<&Path> {
    path.parent()
        .ok_or_else(|| invalid("export path has no parent directory"))
}

fn require_dir(path: &Path) -> io::Result<()> {
    if !fs::symlink_metadata(path)?.is_dir() {
        return Err(invalid(format!(
            "not an export directory: {}",
            path.display()
        )));
    }
    Ok(())
}

fn file_bytes(path: &Path) -> io::Result<u64> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(invalid(format!(
            "not a nonempty export file: {}",
            path.display()
        )));
    }
    Ok(meta.len())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Member {
    sha256: Sha256Digest,
    bytes: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Evidence {
    pub checkpoint_sha256: Sha256Digest,
    canonical_bundle_sha256: Sha256Digest,
    pub manifest_sha256: Sha256Digest,
    primary: String,
    files: BTreeMap<String, Member>,
    manifest: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    held_out: Option<Selection>,
}

impl Evidence {
    pub fn collect(
        root: &Path,
        target: Target,
        source: &Source,
        canonical: &VerifiedBundle,
        primary_sha256: Sha256Digest,
        held_out: Option<Selection>,
    ) -> JobResult<Self> {
        let path = root.join(MANIFEST);
        let bytes = read_metadata(&path)?;
        let manifest_sha256 = Sha256Digest::of(&bytes);
        let manifest = serde_json::from_slice(&bytes)?;
        let canonical_bundle_sha256 = canonical.digest().parse()?;
        let primary = target.filename();
        let mut files = BTreeMap::new();
        for name in names(target) {
            let hash = match name.as_str() {
                MANIFEST => manifest_sha256,
                "source/manifest.json" => canonical_bundle_sha256,
                n if n == primary => primary_sha256,
                n => canonical
                    .manifest()
                    .checksums
                    .get(n.strip_prefix("source/").unwrap_or(n))
                    .ok_or_else(|| invalid(format!("canonical bundle has no checksum for {n}")))?
                    .parse()?,
            };
            files.insert(
                name.clone(),
                Member {
                    sha256: hash,
                    bytes: file_bytes(&root.join(name))?,
                },
            );
        }
        // Library publishers have synced member contents. This sync covers
        // our final layout changes before the parent directory is moved.
        File::open(root)?.sync_all()?;
        Ok(Self {
            checkpoint_sha256: source.digest,
            canonical_bundle_sha256,
            manifest_sha256,
            primary: primary.into(),
            files,
            manifest,
            held_out,
        })
    }

    pub fn from_record(record: &ExportRecord, target: Target) -> JobResult<Self> {
        let proof: Self = Self::deserialize(
            record
                .validation_json
                .as_ref()
                .ok_or_else(|| invalid("export is missing its validation receipt"))?,
        )?;
        let digest: Sha256Digest = record
            .file_path_digest
            .as_ref()
            .ok_or_else(|| invalid("export is missing its manifest digest"))?
            .parse()?;
        if proof.manifest_sha256 != digest
            || proof.primary != target.filename()
            || proof.files.len() != names(target).len()
            || names(target)
                .iter()
                .any(|name| !proof.files.contains_key(name))
            || proof.files.get(MANIFEST).is_none_or(|m| m.sha256 != digest)
            || record.file_bytes != Some(proof.primary_bytes()?)
        {
            return Err(
                invalid("export validation receipt disagrees with recorded provenance").into(),
            );
        }
        Ok(proof)
    }

    pub fn primary_bytes(&self) -> io::Result<u64> {
        self.files
            .get(&self.primary)
            .map(|m| m.bytes)
            .ok_or_else(|| invalid("export receipt has no primary file"))
    }

    pub fn verify(
        &self,
        root: &Path,
        mut check: impl FnMut() -> Result<(), WorkerError>,
    ) -> JobResult {
        require_dir(root)?;
        if self.files.contains_key("source/manifest.json") {
            require_dir(&root.join("source"))?;
        }
        let mut buffer = [0; 32 * 1024];
        for (name, expected) in &self.files {
            check()?;
            let path = root.join(name);
            if file_bytes(&path)? != expected.bytes {
                return Err(invalid(format!("export member {name} has a different length")).into());
            }
            let mut input = File::open(path)?.take(expected.bytes.saturating_add(1));
            let mut sha = Sha256::new();
            let mut bytes = 0;
            loop {
                let n = input.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                sha.update(&buffer[..n]);
                bytes += n as u64;
                check()?;
            }
            let digest: [u8; 32] = sha.finalize().into();
            if bytes != expected.bytes || Sha256Digest::from(digest) != expected.sha256 {
                return Err(
                    invalid(format!("export member {name} failed checksum verification")).into(),
                );
            }
        }
        Ok(())
    }
}

fn names(target: Target) -> Vec<String> {
    let mut names = vec![MANIFEST.into(), target.filename().into()];
    match target {
        Target::SafeTensors => {
            names.extend(COMPANIONS.map(String::from));
            names.push(MODEL_CARD.into());
        }
        Target::Onnx | Target::Gguf(_) => names.extend(COMPANIONS.map(String::from)),
        Target::Packed(_) => names.extend(
            COMPANIONS
                .into_iter()
                .chain([MODEL_CARD, MANIFEST, CANONICAL_WEIGHTS])
                .map(|name| format!("source/{name}")),
        ),
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_commit_never_replaces_existing_directory_and_recovery_checks_sidecars() -> JobResult {
        let home = tempfile::tempdir()?;
        let root = export_root(home.path())?;
        let manifest = b"{\"format\":\"fixture\"}";
        let digest = Sha256Digest::of(manifest);
        let destination = root.join(digest.to_string());
        let first = Scratch::new(&root, Uuid::now_v7())?;
        let second = Scratch::new(&root, Uuid::now_v7())?;
        fs::create_dir(first.output())?;
        fs::create_dir(second.output())?;
        fs::write(first.output().join(MANIFEST), manifest)?;
        fs::write(first.output().join("tokenizer.json"), b"original")?;
        fs::write(second.output().join(MANIFEST), b"invalid replacement")?;
        let member = |bytes: &[u8]| Member {
            sha256: Sha256Digest::of(bytes),
            bytes: bytes.len() as u64,
        };
        let proof = Evidence {
            checkpoint_sha256: digest,
            canonical_bundle_sha256: digest,
            manifest_sha256: digest,
            primary: "tokenizer.json".into(),
            files: BTreeMap::from([
                (MANIFEST.into(), member(manifest)),
                ("tokenizer.json".into(), member(b"original")),
            ]),
            manifest: serde_json::from_slice(manifest)?,
            held_out: None,
        };
        install(Some(&first.output()), &destination)?;
        assert!(
            matches!(install(Some(&second.output()), &destination), Err(e) if e.kind() == io::ErrorKind::AlreadyExists),
            "a newly staged export cannot replace an existing digest directory",
        );
        proof.verify(&destination, || Ok(()))?;
        install(None, &destination)?;
        fs::write(destination.join("tokenizer.json"), b"modified")?;
        assert!(
            proof.verify(&destination, || Ok(())).is_err(),
            "a same-length mutated sidecar must not be accepted for recovery",
        );
        Ok(())
    }
}
