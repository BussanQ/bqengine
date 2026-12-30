//! Offline-first DFlash2 resolution. Downloads use a fixed repository per
//! architecture, immutable revision URLs, bounded streaming and atomic publication.
use crate::{regular, safetensors_header, sorted_files};
use anyhow::{bail, ensure, Context, Result};
use bq_core::Family;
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
    /// Network access is disabled unless the host explicitly enables it.
    pub download: bool,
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

fn hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}
fn repo_dir(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

pub(crate) fn payload(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = vec![];
    for path in sorted_files(dir)? {
        if path.extension().is_some_and(|v| v == "safetensors")
            && !path.file_name().unwrap().to_string_lossy().starts_with('.')
        {
            out.push(path);
        }
    }
    ensure!(
        out.iter()
            .any(|p| p.file_name().unwrap() != "mask_embedding.safetensors"),
        "no draft tensors in {}",
        dir.display()
    );
    if dir.join("model.safetensors.index.json").is_file() {
        let idx = crate::read_json(&dir.join("model.safetensors.index.json"))?;
        for file in idx["weight_map"]
            .as_object()
            .context("invalid draft index")?
            .values()
        {
            let name = file.as_str().context("invalid draft shard")?;
            ensure!(
                out.iter().any(|p| p.file_name().unwrap() == name),
                "missing draft shard {name}"
            );
        }
    }
    Ok(out)
}

impl Hub {
    pub fn resolve_draft(
        &self,
        family: Family,
        explicit: Option<&Path>,
        near: &[PathBuf],
        check: impl Fn(&Path) -> Result<()>,
    ) -> Result<PathBuf> {
        let validate = |dir: &Path| -> Result<()> {
            let config = dir.join("config.json");
            regular(&config)?;
            check(&config)?;
            for item in payload(dir)? {
                safetensors_header(&item)?;
            }
            Ok(())
        };
        if let Some(path) = explicit {
            ensure!(
                self.revision.is_none(),
                "use either a local draft or a draft revision"
            );
            let dir = if path.is_file() {
                path.parent().context("draft path has no parent")?
            } else {
                path
            };
            validate(dir).with_context(|| format!("invalid draft at {}", dir.display()))?;
            return Ok(dir.to_path_buf());
        }
        if let Some(rev) = &self.revision {
            ensure!(hex(rev, 40), "expected a full draft commit hash");
        }
        let base = match &self.home {
            Some(p) => p.to_owned(),
            None => home()?,
        }
        .join("drafts");
        let mut candidates = vec![];
        if self.revision.is_none() {
            candidates.extend(near.iter().map(|p| p.join("draft")));
        }
        let hf = env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HF_HOME").map(|d| PathBuf::from(d).join("hub")))
            .or_else(|| {
                env::var_os("HOME").map(|d| PathBuf::from(d).join(".cache/huggingface/hub"))
            });
        let repo = family.draft();
        let mut repos = vec![repo];
        if family == Family::Qwen4 && self.revision.is_none() {
            repos.push("RadixArk/Qwen4-35B-A3B-Dflash2");
        }
        for id in repos {
            for root in std::iter::once(&base).chain(hf.iter()) {
                let dir = root.join(repo_dir(id));
                let snapshots = dir.join("snapshots");
                if let Some(rev) = &self.revision {
                    candidates.push(snapshots.join(rev));
                    continue;
                }
                if let Ok(rev) = fs::read_to_string(dir.join("refs/main")) {
                    if hex(rev.trim(), 40) {
                        candidates.push(snapshots.join(rev.trim()));
                    }
                }
                if let Ok(items) = fs::read_dir(&snapshots) {
                    let mut paths = items
                        .filter_map(Result::ok)
                        .filter(|v| hex(&v.file_name().to_string_lossy(), 40))
                        .map(|d| d.path())
                        .collect::<Vec<_>>();
                    paths.sort();
                    candidates.extend(paths);
                }
            }
        }
        let mut rejected = Vec::new();
        for dir in candidates.into_iter().filter(|p| p.is_dir()) {
            match validate(&dir) {
                Ok(()) => return Ok(dir),
                Err(e) => rejected.push(format!("{} ({e:#})", dir.display())),
            }
        }
        if !self.download {
            let extra = if rejected.is_empty() {
                String::new()
            } else {
                format!(", rejected {}", rejected.join(", "))
            };
            bail!(
                "no compatible {repo} cached{extra}. Supply a local draft or enable draft download"
            );
        }
        let path = download(&base, repo, self.revision.as_deref(), &check)?;
        validate(&path)?;
        Ok(path)
    }
}

#[derive(Deserialize)]
struct Manifest {
    sha: String,
    siblings: Vec<Item>,
}
#[derive(Deserialize)]
struct Item {
    rfilename: String,
    size: u64,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    sha256: String,
}

impl Manifest {
    fn select(&self) -> Result<Vec<&Item>> {
        ensure!(hex(&self.sha, 40), "invalid revision from hub");
        let mut out = vec![];
        let mut bytes = 0u64;
        for item in &self.siblings {
            let name = item.rfilename.as_str();
            if name.contains('/')
                || !(name == "config.json"
                    || name == "model.safetensors.index.json"
                    || name.ends_with(".safetensors"))
            {
                continue;
            }
            ensure!(
                name.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                    && !name.starts_with('.')
                    && item.size > 0
                    && !out.iter().any(|i: &&Item| i.rfilename == name),
                "invalid draft file {name}"
            );
            if name.ends_with(".safetensors") {
                ensure!(
                    item.lfs.as_ref().is_some_and(|v| hex(&v.sha256, 64)),
                    "missing SHA256 for {name}"
                );
            } else {
                ensure!(item.size <= 8 << 20, "excessive metadata");
            }
            bytes = bytes
                .checked_add(item.size)
                .context("invalid draft length")?;
            ensure!(bytes <= 8 << 30, "draft exceeds 8 GiB");
            out.push(item);
        }
        out.sort_by_key(|i| i.rfilename != "config.json");
        ensure!(
            out.first().is_some_and(|i| i.rfilename == "config.json")
                && out.iter().any(|i| i.rfilename.ends_with(".safetensors")
                    && i.rfilename != "mask_embedding.safetensors"),
            "not a DFlash2 release"
        );
        Ok(out)
    }
}

fn transfer(mut src: impl Read, item: &Item, file: &mut File) -> Result<()> {
    let mut hash = Sha256::new();
    let mut bytes = 0;
    let mut buf = vec![0; 256 * 1024];
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        ensure!(bytes <= item.size, "oversized draft file");
        hash.update(&buf[..n]);
        file.write_all(&buf[..n])?;
    }
    ensure!(bytes == item.size, "incomplete draft file");
    if let Some(lfs) = &item.lfs {
        ensure!(
            format!("{:x}", hash.finalize()).eq_ignore_ascii_case(&lfs.sha256),
            "draft digest mismatch"
        );
    }
    file.sync_all()?;
    Ok(())
}

fn download(
    cache: &Path,
    repo: &str,
    revision: Option<&str>,
    check: &impl Fn(&Path) -> Result<()>,
) -> Result<PathBuf> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_global(Some(Duration::from_secs(3600)))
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
    let plan = info.select()?;
    let base = cache.join(repo_dir(repo));
    let dir = base.join("snapshots");
    fs::create_dir_all(&dir)?;
    let final_dir = dir.join(&info.sha);
    let stage = tempfile::Builder::new()
        .prefix(".incoming-")
        .tempdir_in(&dir)?;
    for item in plan {
        let path = stage.path().join(&item.rfilename);
        let url = format!(
            "https://huggingface.co/{repo}/resolve/{}/{}",
            info.sha, item.rfilename
        );
        let mut response = agent.get(&url).call()?;
        let mut file = File::create_new(&path)?;
        transfer(response.body_mut().as_reader(), item, &mut file)
            .with_context(|| format!("downloading {}", item.rfilename))?;
        if item.rfilename == "config.json" {
            check(&path)?;
        } else if item.rfilename.ends_with(".safetensors") {
            safetensors_header(&path)?;
        }
    }
    payload(stage.path())?;
    match fs::rename(stage.path(), &final_dir) {
        Ok(()) => {}
        Err(_) if final_dir.is_dir() => { /* another writer published this revision */ }
        Err(e) => return Err(e.into()),
    }
    if revision.is_none() {
        let refs = base.join("refs");
        fs::create_dir_all(&refs)?;
        let mut tmp = tempfile::NamedTempFile::new_in(&refs)?;
        tmp.write_all(info.sha.as_bytes())?;
        tmp.persist(refs.join("main"))?;
    }
    Ok(final_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_verified_transfer() {
        let body = b"fixture";
        let item = Item {
            rfilename: "model.safetensors".into(),
            size: 7,
            lfs: Some(Lfs {
                sha256: format!("{:x}", Sha256::digest(body)),
            }),
        };
        transfer(&body[..], &item, &mut tempfile::tempfile().unwrap()).unwrap();
        for broken in ["fixture!", "fixtur", "fixturX"] {
            assert!(
                transfer(broken.as_bytes(), &item, &mut tempfile::tempfile().unwrap()).is_err()
            );
        }
        let manifest = Manifest {
            sha: "1".repeat(40),
            siblings: vec![
                item,
                Item {
                    rfilename: "config.json".into(),
                    size: 1,
                    lfs: None,
                },
            ],
        };
        assert_eq!(manifest.select().unwrap()[0].rfilename, "config.json");
    }
}
