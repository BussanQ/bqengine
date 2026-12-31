//! Offline-first DFlash2 resolution for each supported model family.
use crate::{hub::*, regular, safetensors_header, sorted_files};
use anyhow::{bail, ensure, Context, Result};
use bq_core::Family;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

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
        let base = self.root()?.join("drafts");
        let mut candidates = vec![];
        if self.revision.is_none() {
            candidates.extend(near.iter().map(|p| p.join("draft")));
        }
        let hf = hf_cache();
        let repo = family.draft();
        let mut repos = vec![repo];
        if family == Family::Qwen4 && self.revision.is_none() {
            repos.push("RadixArk/Qwen4-35B-A3B-Dflash2");
        }
        for id in repos {
            for root in std::iter::once(&base).chain(hf.iter()) {
                candidates.extend(snapshots(
                    &root.join(repo_dir(id)),
                    self.revision.as_deref(),
                ));
            }
        }
        // Splash local installs can link to a compatible draft outside HF.
        // Only read the two data formats checked by validate, never run code.
        #[cfg(target_os = "macos")]
        if self.revision.is_none() && self.home.is_none() {
            if let Some(home) = std::env::var_os("HOME") {
                let root =
                    PathBuf::from(home).join("Library/Application Support/Splash/models/.resolved");
                if let Ok(entries) = fs::read_dir(root) {
                    let mut dirs = entries
                        .filter_map(Result::ok)
                        .map(|e| e.path().join("draft"))
                        .collect::<Vec<_>>();
                    dirs.sort();
                    candidates.extend(dirs);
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
        if !self.download || self.is_offline() {
            let extra = if rejected.is_empty() {
                String::new()
            } else {
                format!(", rejected {}", rejected.join(", "))
            };
            bail!("no compatible {repo} cached{extra}. supply a local --draft or enable downloads");
        }
        let path = download(&base, repo, self.revision.as_deref(), &check)?;
        validate(&path)?;
        Ok(path)
    }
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

fn download(
    cache: &Path,
    repo: &str,
    revision: Option<&str>,
    check: &impl Fn(&Path) -> Result<()>,
) -> Result<PathBuf> {
    let (agent, info) = manifest(repo, revision)?;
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
        fetch(&agent, repo, &info.sha, item, &mut File::create_new(&path)?)?;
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
        publish_ref(&base, &info.sha)?;
    }
    Ok(final_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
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
