//! Shared Hugging Face cache discovery and verified, revision-pinned transfers.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Debug, Clone, Default)]
pub struct Hub {
    /// BQEngine's private cache. Also searches the standard HF cache read-only.
    pub home: Option<PathBuf>,
    /// Allow automatic draft downloads for a local model path.
    pub download: bool,
    /// Disable all network access, including explicit repository identifiers.
    pub offline: bool,
    /// Hugging Face commit hash, not a moving branch.
    pub revision: Option<String>,
}

pub(crate) fn home() -> Result<PathBuf> {
    Ok(if let Some(path) = env::var_os("BQENGINE_HOME") {
        path.into()
    } else {
        PathBuf::from(env::var_os("HOME").context("set BQENGINE_HOME")?).join(".cache/bqengine")
    })
}

pub(crate) fn hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}
pub(crate) fn repo_dir(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

impl Hub {
    pub(crate) fn root(&self) -> Result<PathBuf> {
        self.home.clone().map_or_else(home, Ok)
    }

    pub(crate) fn is_offline(&self) -> bool {
        self.offline
            || env::var("HF_HUB_OFFLINE").is_ok_and(|s| {
                matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "1" | "yes" | "true" | "on"
                )
            })
    }
}

pub(crate) fn hf_cache() -> Option<PathBuf> {
    env::var_os("HF_HUB_CACHE")
        .or_else(|| env::var_os("HUGGINGFACE_HUB_CACHE"))
        .map(PathBuf::from)
        .or_else(|| env::var_os("HF_HOME").map(|d| PathBuf::from(d).join("hub")))
        .or_else(|| env::var_os("HOME").map(|d| PathBuf::from(d).join(".cache/huggingface/hub")))
}

/// Try the local main revision first, then any other cached revision.
/// A newer revision can be partial or contain a different quantization.
pub(crate) fn snapshots(dir: &Path, revision: Option<&str>) -> Vec<PathBuf> {
    let root = dir.join("snapshots");
    if let Some(rev) = revision {
        return vec![root.join(rev)];
    }
    let mut paths = Vec::new();
    if let Ok(rev) = fs::read_to_string(dir.join("refs/main")) {
        if hex(rev.trim(), 40) {
            paths.push(root.join(rev.trim()));
        }
    }
    if let Ok(items) = fs::read_dir(&root) {
        let mut others = items
            .filter_map(Result::ok)
            .filter(|v| hex(&v.file_name().to_string_lossy(), 40))
            .map(|d| d.path())
            .filter(|p| !paths.contains(p))
            .collect::<Vec<_>>();
        others.sort();
        paths.extend(others);
    }
    paths
}

#[derive(Deserialize)]
pub(crate) struct Manifest {
    pub sha: String,
    pub siblings: Vec<Item>,
}
#[derive(Deserialize)]
pub(crate) struct Item {
    pub rfilename: String,
    pub size: u64,
    pub lfs: Option<Lfs>,
}
#[derive(Deserialize)]
pub(crate) struct Lfs {
    pub sha256: String,
}

pub(crate) fn transfer(mut src: impl Read, item: &Item, file: &mut File) -> Result<()> {
    let mut hash = Sha256::new();
    let mut bytes = 0;
    let mut buf = vec![0; 256 * 1024];
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        ensure!(bytes <= item.size, "oversized file");
        hash.update(&buf[..n]);
        file.write_all(&buf[..n])?;
    }
    ensure!(bytes == item.size, "incomplete file");
    if let Some(lfs) = &item.lfs {
        ensure!(
            format!("{:x}", hash.finalize()).eq_ignore_ascii_case(&lfs.sha256),
            "file digest mismatch"
        );
    }
    file.sync_all()?;
    Ok(())
}

pub(crate) fn manifest(repo: &str, revision: Option<&str>) -> Result<(ureq::Agent, Manifest)> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_per_read(Some(Duration::from_secs(120)))
        .timeout_global(Some(Duration::from_secs(24 * 3600)))
        .build()
        .into();
    let url = format!(
        "https://huggingface.co/api/models/{repo}/revision/{}?blobs=true",
        revision.unwrap_or("main")
    );
    let info: Manifest = agent
        .get(&url)
        .call()?
        .body_mut()
        .with_config()
        .limit(4 << 20)
        .read_json()?;
    ensure!(
        revision.is_none_or(|r| r.eq_ignore_ascii_case(&info.sha)),
        "hub returned a different revision"
    );
    ensure!(hex(&info.sha, 40), "invalid revision from hub");
    Ok((agent, info))
}

pub(crate) fn fetch(
    agent: &ureq::Agent,
    repo: &str,
    sha: &str,
    item: &Item,
    file: &mut File,
) -> Result<()> {
    eprintln!(
        "下载 {repo}/{} ({} MiB)",
        item.rfilename,
        item.size.div_ceil(1 << 20)
    );
    let url = format!(
        "https://huggingface.co/{repo}/resolve/{sha}/{}",
        item.rfilename
    );
    let mut response = agent.get(&url).call()?;
    transfer(response.body_mut().as_reader(), item, file)
        .with_context(|| format!("downloading {}", item.rfilename))
}

pub(crate) fn publish_ref(base: &Path, sha: &str) -> Result<()> {
    let refs = base.join("refs");
    fs::create_dir_all(&refs)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&refs)?;
    tmp.write_all(sha.as_bytes())?;
    tmp.persist(refs.join("main"))?;
    Ok(())
}
