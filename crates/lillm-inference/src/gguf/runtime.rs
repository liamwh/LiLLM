use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::bundle::ExportError;
use crate::capability::GgufPrecision;
use crate::export_support::{invalid, io, read_bounded, runtime, write_file};

pub(super) const VERSION: &str = "1.1.0 (build 12359, commit b1b770d)";
pub(super) const MAX_SCORES: usize = 8 * 1024 * 1024;
const MAX_LOG: usize = 2 * 1024 * 1024;
const MAX_RESPONSE: usize = MAX_SCORES * 4 + 16 * 4096 * 5 + 4096;

pub(super) struct Runtime {
    root: PathBuf,
}

impl Runtime {
    pub(super) fn check(directory: &Path) -> Result<Self, ExportError> {
        let root = std::env::var_os("LILLM_LLAMA_CPP_BIN")
            .filter(|p| !p.is_empty())
            .ok_or_else(|| {
                runtime(
                    "set LILLM_LLAMA_CPP_BIN to the pinned CPU llama.cpp tools from nix develop",
                )
            })?;
        let root = std::fs::canonicalize(root).map_err(runtime)?;
        let this = Self { root };
        let output = this.run(directory, "version", std::iter::empty::<&OsStr>())?;
        if !output
            .lines()
            .any(|line| line.trim() == format!("version: {VERSION}"))
        {
            return Err(runtime(format!(
                "expected llama.cpp {VERSION}, got {}",
                output.trim()
            )));
        }
        Ok(this)
    }

    pub(super) fn quantise(
        &self,
        directory: &Path,
        source: &Path,
        target: &Path,
        precision: GgufPrecision,
    ) -> Result<(), ExportError> {
        let kind = match precision {
            GgufPrecision::Q8_0 => "Q8_0",
            GgufPrecision::Q4KM => "Q4_K_M",
            GgufPrecision::F32 => return Err(invalid("FP32 is not a quantiser")),
        };
        self.run(
            directory,
            "quantise",
            [source.as_os_str(), target.as_os_str(), OsStr::new(kind)],
        )?;
        File::open(target)
            .and_then(|f| f.sync_all())
            .map_err(io(target))
    }

    pub(super) fn evaluate(
        &self,
        directory: &Path,
        model: &Path,
        request: &[u8],
    ) -> Result<Vec<u8>, ExportError> {
        let request_path = directory.join("request.bin");
        let response_path = directory.join("response.bin");
        write_file(&request_path, request)?;
        self.run(
            directory,
            "evaluate",
            [
                model.as_os_str(),
                request_path.as_os_str(),
                response_path.as_os_str(),
            ],
        )?;
        read_bounded(&response_path, MAX_RESPONSE)
    }

    fn run(
        &self,
        directory: &Path,
        program: &str,
        args: impl IntoIterator<Item = impl AsRef<OsStr>>,
    ) -> Result<String, ExportError> {
        let executable = self.root.join("lillm-llama-validate");
        let log = directory.join(format!("{program}.log"));
        let log_file = tempfile::tempfile_in(directory).map_err(io(&log))?;
        let mut reader = log_file.try_clone().map_err(io(&log))?;
        let output = log_file.try_clone().map_err(io(&log))?;
        // No inherited LLAMA_ARG_*, plugin overrides, CPU thread overrides,
        // credentials, proxy settings or GPU device selectors.
        let mut child = Command::new(&executable)
            .arg(std::process::id().to_string())
            .arg(program)
            .args(args)
            .env_clear()
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(output)
            .stderr(log_file)
            .spawn()
            .map_err(io(&executable))?;
        let started = Instant::now();
        let outcome = loop {
            let too_large = match reader.metadata() {
                Ok(metadata) => metadata.len() > MAX_LOG as u64,
                Err(error) => {
                    stop(&mut child)?;
                    return Err(io(&log)(error));
                }
            };
            if too_large || started.elapsed() > Duration::from_secs(30) {
                stop(&mut child)?;
                return Err(runtime(format!(
                    "{program} exceeded its output or 30 s runtime bound"
                )));
            }
            match child.try_wait() {
                Ok(Some(outcome)) => break outcome,
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(error) => {
                    stop(&mut child)?;
                    return Err(io(&executable)(error));
                }
            }
        };
        use std::io::{Read, Seek};
        reader.rewind().map_err(io(&log))?;
        let mut bytes = Vec::new();
        reader
            .take(MAX_LOG as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(io(&log))?;
        if bytes.len() > MAX_LOG {
            return Err(runtime(format!("{program} exceeded its output bound")));
        }
        let log = String::from_utf8_lossy(&bytes).into_owned();
        if !outcome.success() {
            let tail: Vec<_> = log.lines().rev().take(12).collect();
            return Err(runtime(format!(
                "{program} {outcome}: {}",
                tail.into_iter().rev().collect::<Vec<_>>().join("\n")
            )));
        }
        Ok(log)
    }
}

fn stop(child: &mut Child) -> Result<(), ExportError> {
    match child.kill() {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => (),
        Err(error) => return Err(runtime(error)),
    }
    child.wait().map_err(runtime)?;
    Ok(())
}
