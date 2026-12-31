//! Resolve owner/repo:quantization without contacting the Hub on a cache hit.
use crate::{gguf_paths, hub::*, sorted_files};
use anyhow::{ensure, Context, Result};
use bq_formats::Gguf;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

fn component(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn spec(path: &Path) -> Result<Option<(&str, &str)>> {
    if path.is_absolute() || path.exists() || path.is_symlink() || path.starts_with(".") {
        return Ok(None);
    }
    let Some((repo, variant)) = path.to_str().and_then(|s| s.split_once(':')) else {
        return Ok(None);
    };
    ensure!(
        repo.split_once('/')
            .is_some_and(|(owner, name)| component(owner)
                && component(name)
                && !owner.contains("--")
                && !name.contains("--"))
            && component(variant),
        "expected a local model path or owner/repo:quantization"
    );
    Ok(Some((repo, variant)))
}

/// Only a single file or the first part can start a group. Do not treat
/// UD-Q4_K_M as Q4_K_M, or a projector / MTP file as a target.
fn parts(name: &str, variant: &str) -> Option<Vec<String>> {
    let file = if let Some((dir, file)) = name.split_once('/') {
        if !dir.eq_ignore_ascii_case(variant) {
            return None;
        }
        file
    } else {
        name
    };
    if !component(file) {
        return None;
    }
    let stem = file.strip_suffix(".gguf")?;
    let (stem, count) = if let Some((prefix, n)) = stem.rsplit_once("-00001-of-") {
        let count = n.parse::<usize>().ok()?;
        if n.len() != 5 || !(1..=128).contains(&count) {
            return None;
        }
        (prefix, Some(count))
    } else {
        (stem, None)
    };
    let key = stem.to_ascii_uppercase();
    let suffix = variant.to_ascii_uppercase();
    if key.starts_with("MMPROJ") || key.split('-').any(|p| p == "MTP") {
        return None;
    }
    if key != suffix {
        let base = key.strip_suffix(&suffix)?.strip_suffix(['-', '.'])?;
        if base.ends_with("-UD") || base == "UD" {
            return None;
        }
    }
    Some(match count {
        None => vec![name.into()],
        Some(n) => (1..=n)
            .map(|i| name.replace("-00001-of-", &format!("-{i:05}-of-")))
            .collect(),
    })
}

fn check(first: &Path, count: usize) -> Result<()> {
    let header = Gguf::open(first)?;
    ensure!(
        gguf_paths(first, &header)?.len() == count,
        "GGUF split count mismatch"
    );
    Ok(())
}

fn cached(root: &Path, variant: &str) -> Option<PathBuf> {
    let nested = fs::read_dir(root).ok()?.filter_map(Result::ok).find(|e| {
        e.file_name()
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case(variant))
            && e.path().is_dir()
    });
    for dir in nested
        .map(|e| e.path())
        .into_iter()
        .chain([root.to_owned()])
    {
        for first in sorted_files(&dir).unwrap_or_default() {
            let Some(group) = first
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| parts(n, variant))
            else {
                continue;
            };
            if check(&first, group.len()).is_ok() {
                return Some(first);
            }
        }
    }
    None
}

const PROJECTORS: [&str; 4] = [
    "mmproj.gguf",
    "mmproj-F16.gguf",
    "mmproj-BF16.gguf",
    "mmproj-F32.gguf",
];

pub(super) fn projector(first: &Path) -> Option<PathBuf> {
    let dir = first.parent()?;
    std::iter::once(dir)
        .chain(dir.parent().filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| hex(s, 40))
        }))
        .flat_map(|p| PROJECTORS.map(|name| p.join(name)))
        .find(|p| p.is_file())
}

fn selection<'a>(manifest: &'a Manifest, variant: &str, vision: bool) -> Result<Vec<&'a Item>> {
    let mut groups = manifest
        .siblings
        .iter()
        .filter_map(|i| parts(&i.rfilename, variant));
    let names = groups
        .next()
        .with_context(|| format!("no GGUF for variant {variant}"))?;
    ensure!(groups.next().is_none(), "ambiguous GGUF variant {variant}");
    let mut items = Vec::new();
    for name in names {
        items.push(
            manifest
                .siblings
                .iter()
                .find(|i| i.rfilename == name)
                .with_context(|| format!("missing GGUF shard {name}"))?,
        );
    }
    if vision {
        if let Some(item) = PROJECTORS
            .iter()
            .find_map(|name| manifest.siblings.iter().find(|i| i.rfilename == *name))
        {
            items.push(item);
        }
    }
    for item in &items {
        ensure!(
            item.size > 0 && item.lfs.as_ref().is_some_and(|v| hex(&v.sha256, 64)),
            "missing size or SHA256 for {}",
            item.rfilename
        );
    }
    Ok(items)
}

// Only needed when repairing an incomplete snapshot. Normal warm starts
// read the GGUF headers without hashing tens of gigabytes of weights.
fn verified(path: &Path, item: &Item) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    if !file
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == item.size)
    {
        return false;
    }
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash).is_ok()
        && item
            .lfs
            .as_ref()
            .is_some_and(|l| format!("{:x}", hash.finalize()).eq_ignore_ascii_case(&l.sha256))
}

fn install(
    base: &Path,
    hf: Option<&Path>,
    info: &Manifest,
    variant: &str,
    vision: bool,
    mut download: impl FnMut(&Item, &mut File) -> Result<()>,
) -> Result<PathBuf> {
    let plan = selection(info, variant, vision)?;
    let revision = Path::new("snapshots").join(&info.sha);
    let root = base.join(&revision);
    let first = root.join(&plan[0].rfilename);
    let count = parts(&plan[0].rfilename, variant).unwrap().len();
    for item in plan {
        let dest = root.join(&item.rfilename);
        if verified(&dest, item) {
            continue;
        }
        let parent = dest.parent().unwrap();
        fs::create_dir_all(parent)?;
        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        // Never write into the external Hub cache. Reuse a matching shard
        // of the pinned revision when another tool left the download partial.
        let local = hf.and_then(|p| {
            let hash = &item.lfs.as_ref()?.sha256;
            let blob = p.join("blobs").join(hash);
            let path = if blob.is_file() {
                blob
            } else {
                p.join(&revision).join(&item.rfilename)
            };
            verified(&path, item).then_some(path)
        });
        if let Some(path) = local {
            fs::copy(path, temp.path())?;
            temp.as_file().sync_all()?;
        } else {
            download(item, temp.as_file_mut())?;
        }
        Gguf::open(temp.path()).with_context(|| format!("invalid GGUF {}", item.rfilename))?;
        temp.persist(&dest)?;
    }
    check(&first, count)?;
    publish_ref(base, &info.sha)?;
    Ok(first)
}

impl Hub {
    /// None denotes a local path. Downloads are only implicit for explicit
    /// owner/repo:variant identifiers, never for missing local paths.
    pub fn resolve_gguf(&self, path: &Path, vision: bool) -> Result<Option<PathBuf>> {
        let Some((repo, variant)) = spec(path)? else {
            return Ok(None);
        };
        let private = self.root()?.join("models").join(repo_dir(repo));
        let hf = hf_cache().map(|p| p.join(repo_dir(repo)));
        for dir in std::iter::once(&private).chain(hf.iter()) {
            for snapshot in snapshots(dir, None) {
                if let Some(file) = cached(&snapshot, variant) {
                    eprintln!("使用本地模型缓存 {}", file.display());
                    return Ok(Some(file));
                }
            }
        }
        ensure!(
            !self.is_offline(),
            "offline: no complete cached GGUF for {repo}:{variant}"
        );
        eprintln!("未找到完整缓存，查询 Hugging Face {repo}:{variant}");
        let (agent, info) =
            manifest(repo, None).with_context(|| format!("fetching manifest for {repo}"))?;
        let file = install(
            &private,
            hf.as_deref(),
            &info,
            variant,
            vision,
            |item, file| fetch(&agent, repo, &info.sha, item, file),
        )?;
        Ok(Some(file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(index: u32, count: u32) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        for (name, value) in [("split.no", index), ("split.count", count)] {
            b.extend((name.len() as u64).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend(4u32.to_le_bytes());
            b.extend(value.to_le_bytes());
        }
        b
    }

    fn item(name: &str, data: &[u8]) -> Item {
        Item {
            rfilename: name.into(),
            size: data.len() as u64,
            lfs: Some(Lfs {
                sha256: format!("{:x}", Sha256::digest(data)),
            }),
        }
    }

    const V: &str = "UD-Q4_K_XL";
    const FIRST: &str = "UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf";
    const SECOND: &str = "UD-Q4_K_XL/model-UD-Q4_K_XL-00002-of-00002.gguf";

    #[test]
    fn local_paths_and_exact_quantizations() {
        assert!(spec(Path::new("missing.gguf")).unwrap().is_none());
        assert!(spec(Path::new("./foo/bar:Q4")).unwrap().is_none());
        assert!(spec(Path::new("foo/bar:../escape")).is_err());
        assert!(spec(Path::new("a/../repo:Q4")).is_err());
        assert_eq!(
            spec(Path::new("org/repo:UD-Q4_K_XL")).unwrap(),
            Some(("org/repo", V))
        );
        assert_eq!(parts(FIRST, V).unwrap(), [FIRST, SECOND]);
        assert!(parts("model-UD-Q4_K_XL.gguf", "Q4_K_XL").is_none());
        assert!(parts("mmproj-F16.gguf", "F16").is_none());
        assert!(parts("MTP/model-UD-Q4_K_XL.gguf", V).is_none());
        assert!(parts("UD-Q4_K_XL/../model-UD-Q4_K_XL.gguf", V).is_none());
        assert_eq!(
            parts("model-Q8_0.gguf", "q8_0").unwrap(),
            ["model-Q8_0.gguf"]
        );
    }

    #[test]
    fn offline_search_never_mixes_snapshots() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let h = Hub {
            home: Some(tmp.path().into()),
            offline: true,
            ..Default::default()
        };
        let path = Path::new("fixture/bq-split-model:UD-Q4_K_XL");
        let base = tmp.path().join("models/models--fixture--bq-split-model");
        let main = "a".repeat(40);
        let a = base.join("snapshots").join(&main);
        let b = base.join("snapshots").join("b".repeat(40));
        for dir in [&a, &b] {
            fs::create_dir_all(dir.join(V))?;
        }
        publish_ref(&base, &main)?;
        fs::write(a.join(FIRST), shard(0, 2))?;
        fs::write(b.join(SECOND), shard(1, 2))?;
        assert!(h
            .resolve_gguf(path, false)
            .unwrap_err()
            .to_string()
            .contains("offline"));
        fs::write(b.join(FIRST), shard(0, 2))?;
        assert_eq!(h.resolve_gguf(path, false)?, Some(b.join(FIRST)));
        fs::write(a.join(SECOND), shard(1, 2))?;
        assert_eq!(h.resolve_gguf(path, false)?, Some(a.join(FIRST)));
        Ok(())
    }

    #[test]
    fn partial_hf_cache_reuses_only_matching_blobs() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let hf = tmp.path().join("external");
        let base = tmp.path().join("private");
        let a = shard(0, 2);
        let b = shard(1, 2);
        let info = Manifest {
            sha: "a".repeat(40),
            siblings: vec![item(FIRST, &a), item(SECOND, &b)],
        };
        fs::create_dir_all(hf.join("blobs"))?;
        for part in &info.siblings {
            // The second blob is corrupt despite its filename and length.
            fs::write(
                hf.join("blobs").join(&part.lfs.as_ref().unwrap().sha256),
                &a,
            )?;
        }
        let mut fetched = vec![];
        let first = install(&base, Some(&hf), &info, V, false, |part, file| {
            fetched.push(part.rfilename.clone());
            transfer(&b[..], part, file)
        })?;
        assert_eq!(fetched, [SECOND]);
        assert_eq!(fs::read(first)?, a);
        Ok(())
    }

    #[test]
    fn failed_download_is_not_published_and_retry_reuses_verified_parts() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let base = tmp.path();
        let a = shard(0, 2);
        let b = shard(1, 2);
        let mut info = Manifest {
            sha: "c".repeat(40),
            siblings: vec![
                item(FIRST, &a),
                item("model-Q8_0.gguf", &a),
                item("mmproj-F16.gguf", &a),
            ],
        };
        assert!(selection(&info, V, false).is_err());
        info.siblings.push(item(SECOND, &b));
        assert_eq!(selection(&info, V, true)?.len(), 3);
        let root = base.join("snapshots").join(&info.sha);
        // The second file has the right length and the wrong hash.
        assert!(install(base, None, &info, V, false, |item, f| transfer(
            &a[..],
            item,
            f
        ))
        .is_err());
        assert!(root.join(FIRST).is_file());
        assert!(!root.join(SECOND).exists());
        assert!(cached(&root, V).is_none());
        assert!(!base.join("refs/main").exists());
        let first = install(base, None, &info, V, false, |item, f| {
            assert_eq!(item.rfilename, SECOND);
            transfer(&b[..], item, f)
        })?;
        assert_eq!(cached(&root, V), Some(first));
        assert_eq!(fs::read_to_string(base.join("refs/main"))?, info.sha);
        assert!(!root.join("mmproj-F16.gguf").exists());
        Ok(())
    }
}
