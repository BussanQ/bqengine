//! Cache-first model resolution. The private assembly contains metadata and links,
//! never a second copy of the caller's checkpoint. It lives as long as the graph.
mod config;
mod draft;
mod gguf;
mod hub;

use anyhow::{ensure, Context, Result};
use base64::Engine as _;
use bq_core::Family;
use bq_formats::Gguf;
pub use hub::Hub;
use safetensors::tensor::Metadata;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tempfile::TempDir;

#[derive(Debug, Clone)]
pub enum TokenizerSource {
    Gguf(PathBuf),
    Directory(PathBuf),
}

#[derive(Debug, Clone)]
pub struct ModelFiles {
    /// Local GGUF, Safetensors snapshot, assembled directory or owner/repo:variant.
    pub model: PathBuf,
    pub draft: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub projector: Option<PathBuf>,
    pub language_only: bool,
    pub lora: Option<PathBuf>,
    pub loop_adapter: Option<PathBuf>,
    pub hub: Hub,
}

impl ModelFiles {
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            draft: None,
            tokenizer: None,
            projector: None,
            language_only: false,
            lora: None,
            loop_adapter: None,
            hub: Hub::default(),
        }
    }
}

#[derive(Debug)]
pub struct Assembly {
    directory: TempDir,
    pub tokenizer: TokenizerSource,
    pub family: Family,
    pub draft: PathBuf,
    pub loop_adapter: Option<PathBuf>,
    pub identity: String,
    /// Private graph convention. The native descriptor calls all Safetensors
    /// targets mlx-affine regardless of the checkpoint's actual quantization.
    pub graph_format: String,
    /// Storage container and declared encoding, for discovery and diagnostics.
    pub format: &'static str,
    pub encoding: String,
    pub vision: String,
}
impl Assembly {
    pub fn root(&self) -> &Path {
        self.directory.path()
    }
}

pub fn text_path(p: &Path) -> Result<&str> {
    p.to_str().context("model paths must be valid UTF-8")
}

fn sorted_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = vec![];
    for f in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let p = f?.path();
        if p.is_file() {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}
fn regular(p: &Path) -> Result<fs::Metadata> {
    let m = p
        .metadata()
        .with_context(|| format!("opening {}", p.display()))?;
    ensure!(m.is_file(), "expected a regular file {}", p.display());
    Ok(m)
}
fn read_json(path: &Path) -> Result<Value> {
    ensure!(regular(path)?.len() <= 64 << 20, "JSON metadata too large");
    serde_json::from_reader(File::open(path)?)
        .with_context(|| format!("reading {}", path.display()))
}

fn safetensors_header(p: &Path) -> Result<Metadata> {
    let len = regular(p)?.len();
    let mut file = File::open(p)?;
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let n = u64::from_le_bytes(size);
    ensure!(
        (2..=100_000_000).contains(&n) && n + 8 <= len,
        "invalid Safetensors header length in {}",
        p.display()
    );
    let mut bytes = vec![0; n as usize];
    file.read_exact(&mut bytes)?;
    let header: Metadata = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid tensor metadata in {}", p.display()))?;
    ensure!(
        header.data_len() != 0 && header.data_len() as u64 == len - 8 - n,
        "truncated or trailing tensor data in {}",
        p.display()
    );
    Ok(header)
}

fn gguf_paths(p: &Path, header: &Gguf) -> Result<Vec<PathBuf>> {
    let count = if header.has("split.count") {
        header.integer("split.count")?
    } else {
        1
    };
    ensure!((1..=128).contains(&count), "invalid GGUF split count");
    if count == 1 {
        return Ok(vec![p.into()]);
    }
    let name = text_path(Path::new(p.file_name().context("missing GGUF name")?))?;
    let prefix = name
        .strip_suffix(&format!("-00001-of-{count:05}.gguf"))
        .context("point to the first GGUF part")?;
    let mut paths = vec![];
    for i in 1..=count {
        let part = p.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf"));
        let other;
        let h = if i == 1 {
            header
        } else {
            other = Gguf::open(&part)?;
            &other
        };
        ensure!(
            h.integer("split.count")? == count && h.integer("split.no")? == i - 1,
            "wrong GGUF part {}",
            part.display()
        );
        paths.push(part);
    }
    Ok(paths)
}

const VISION_PREFIXES: [&str; 10] = [
    "vision_tower.",
    "model.visual.",
    "model.vision_tower.",
    "visual.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "vision_adapter.",
    "vision_projection.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
];
fn is_vision(key: &str) -> bool {
    VISION_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

fn safetensors_parts(dir: &Path, language_only: bool) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let mut target = vec![];
    let mut vision = vec![];
    let idx = dir.join("model.safetensors.index.json");
    let mut wanted = BTreeMap::new();
    if idx.is_file() {
        let root = read_json(&idx)?;
        for (name, file) in root["weight_map"]
            .as_object()
            .context("bad Safetensors index")?
        {
            if language_only && is_vision(name) {
                continue;
            }
            wanted.insert(
                name.clone(),
                file.as_str()
                    .context("invalid Safetensors shard name")?
                    .to_string(),
            );
        }
        ensure!(!wanted.is_empty(), "empty Safetensors index");
    }
    let files = wanted.values().cloned().collect::<BTreeSet<_>>();
    let mut seen = BTreeSet::new();
    for path in sorted_files(dir)? {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid filename")?;
        if !name.ends_with(".safetensors")
            || (!files.is_empty() && !files.contains(name))
            || name.starts_with('.')
            || matches!(
                name,
                "adapter_model.safetensors" | "mask_embedding.safetensors"
            )
        {
            continue;
        }
        let header = safetensors_header(&path)?;
        let mut has_target = false;
        let mut has_vision = false;
        for (key, _) in header.tensors() {
            if let Some(declared) = wanted.remove(&key) {
                ensure!(declared == name, "tensor {key} in unexpected shard");
            }
            ensure!(seen.insert(key.clone()), "duplicate tensor {key}");
            if is_vision(&key) {
                has_vision = true;
            } else {
                has_target = true;
            }
        }
        if has_target {
            target.push(path.clone())
        }
        if has_vision && !language_only {
            vision.push(path)
        }
    }
    ensure!(
        wanted.is_empty(),
        "incomplete checkpoint, {} missing tensors",
        wanted.len()
    );
    ensure!(
        !target.is_empty(),
        "no Safetensors language weights in {}",
        dir.display()
    );
    Ok((target, vision))
}

struct Links<'a> {
    root: &'a Path,
    files: BTreeMap<String, Value>,
}
impl Links<'_> {
    fn add(&mut self, name: &str, source: &Path) -> Result<()> {
        let meta = regular(source)?;
        let target = self.root.join(name);
        fs::create_dir_all(target.parent().unwrap())?;
        let src = fs::canonicalize(source)?;
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&src, target)?;
            self.files.insert(
                name.into(),
                json!([
                    src,
                    meta.dev(),
                    meta.ino(),
                    meta.len(),
                    meta.mtime(),
                    meta.mtime_nsec(),
                    meta.ctime(),
                    meta.ctime_nsec()
                ]),
            );
        }
        #[cfg(not(unix))]
        {
            fs::hard_link(&src, target)?;
            self.files.insert(name.into(), json!([src, meta.len()]));
        }
        Ok(())
    }
    fn all(&mut self, group: &str, paths: &[PathBuf]) -> Result<()> {
        for p in paths {
            let name = p
                .file_name()
                .and_then(|v| v.to_str())
                .context("bad weight filename")?;
            self.add(&format!("{group}/{name}"), p)?;
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn identify(format: &str, vision: &str, config: &Path, draft: Option<&Path>) -> Result<Family> {
    Family::named(&bq_models::recognize(
        format,
        vision,
        text_path(config)?,
        draft.map(text_path).transpose()?.unwrap_or(""),
    )?)
}
#[cfg(not(target_os = "macos"))]
fn identify(_: &str, _: &str, _: &Path, _: Option<&Path>) -> Result<Family> {
    anyhow::bail!("model graph requires macOS")
}

impl ModelFiles {
    pub fn resolve(&self) -> Result<Assembly> {
        ensure!(
            !(self.projector.is_some() && self.language_only),
            "projector conflicts with language_only"
        );
        let remote = self
            .hub
            .resolve_gguf(&self.model, !self.language_only && self.projector.is_none())?;
        let src = std::path::absolute(remote.as_ref().unwrap_or(&self.model))?;
        let assembled =
            src.is_dir() && src.join("target").is_dir() && src.join("model.json").is_file();
        let base = if src.is_file() {
            src.parent().unwrap().to_path_buf()
        } else {
            src.clone()
        };
        let target = if assembled {
            src.join("target")
        } else {
            src.clone()
        };
        let directory = tempfile::Builder::new().prefix("bq-engine-").tempdir()?;
        let root = directory.path();
        let mut links = Links {
            root,
            files: BTreeMap::new(),
        };
        let mut config;
        let mut vision = "none";
        let mut ggufs = vec![];
        let first = if target.is_dir() {
            let mut has_safetensors = false;
            for p in sorted_files(&target)? {
                let name = p
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if name.ends_with(".gguf") && !name.contains("mmproj") {
                    ggufs.push(p);
                } else if name.ends_with(".safetensors") && name != "adapter_model.safetensors" {
                    has_safetensors = true;
                }
            }
            ensure!(
                ggufs.is_empty() || !has_safetensors,
                "mixed model formats in directory, select the target file explicitly"
            );
            ggufs.first().cloned()
        } else if target.extension().is_some_and(|s| s == "gguf") {
            Some(target.clone())
        } else {
            None
        };
        let encoding;
        let format = if let Some(file) = &first {
            let hdr = Gguf::open(file)?;
            encoding = if hdr.has("general.file_type") {
                format!("gguf-type-{}", hdr.integer("general.file_type")?)
            } else {
                "per-tensor".to_string()
            };
            let (family, text) = config::gguf(&hdr)?;
            config = text;
            let selected = gguf_paths(file, &hdr)?;
            ensure!(
                ggufs.is_empty() || ggufs == selected,
                "multiple GGUF quantizations, select the desired file"
            );
            links.all("target", &selected)?;
            let projector = self.projector.clone().or_else(|| {
                if remote.is_some() {
                    return gguf::projector(file);
                }
                if assembled {
                    Some(src.join("vision/mmproj.gguf"))
                } else {
                    Some(base.join("mmproj.gguf"))
                }
                .filter(|p| p.is_file())
            });
            if !self.language_only {
                if let Some(p) = projector {
                    config::projector(&mut config, family, &Gguf::open(&p)?)?;
                    links.add("vision/mmproj.gguf", &p)?;
                    vision = "gguf";
                }
            }
            "gguf"
        } else {
            ensure!(
                src.is_dir() || src.extension().is_some_and(|s| s == "safetensors"),
                "expected a GGUF or Safetensors snapshot"
            );
            ensure!(
                self.projector.is_none(),
                "GGUF projectors require a GGUF target"
            );
            config = read_json(&base.join("config.json"))?;
            encoding = if let Some(q) = config.get("quantization").and_then(Value::as_object) {
                let mode = q.get("mode").and_then(Value::as_str).unwrap_or("affine");
                if let Some(bits) = q.get("bits").and_then(Value::as_u64) {
                    format!("mlx-{mode}-{bits}bit")
                } else {
                    "mlx-per-module".to_string()
                }
            } else if let Some(method) = config
                .pointer("/quantization_config/quant_method")
                .and_then(Value::as_str)
            {
                method.to_string()
            } else {
                config
                    .get("dtype")
                    .or_else(|| config.get("torch_dtype"))
                    .and_then(Value::as_str)
                    .unwrap_or("per-tensor")
                    .to_string()
            };
            let (shards, mut images) = safetensors_parts(
                if target.is_dir() { &target } else { &base },
                self.language_only,
            )?;
            if src.is_file() {
                ensure!(shards.contains(&src), "file is not a target shard");
            }
            links.all("target", &shards)?;
            if assembled && base.join("vision").is_dir() {
                images = sorted_files(&base.join("vision"))?
                    .into_iter()
                    .filter(|p| p.extension().is_some_and(|s| s == "safetensors"))
                    .collect();
            }
            if !self.language_only && !images.is_empty() {
                links.all("vision", &images)?;
                vision = "safetensors";
            }
            "mlx-affine"
        };
        let config_file = root.join("config.json");
        fs::write(&config_file, serde_json::to_vec(&config)?)?;
        let family =
            identify(format, vision, &config_file, None).context("checking model configuration")?;
        let mut near = vec![base.clone()];
        if remote.is_some() || base.file_name().is_some_and(|n| n == "target") {
            if let Some(p) = base.parent() {
                near.push(p.into());
            }
        }
        let mut hub = self.hub.clone();
        hub.download |= remote.is_some() && self.draft.is_none();
        #[cfg(target_os = "macos")]
        if hub.download && !hub.is_offline() {
            bq_models::check_files(text_path(root)?, format, vision, false)
                .context("checking target weights before download")?;
        }
        let draft = hub.resolve_draft(family, self.draft.as_deref(), &near, |d| {
            ensure!(
                identify(format, vision, &config_file, Some(d))? == family,
                "incompatible DFlash2"
            );
            Ok(())
        })?;
        links.add("draft/config.json", &draft.join("config.json"))?;
        links.all("draft", &draft::payload(&draft)?)?;
        let lora = self
            .lora
            .clone()
            .or_else(|| (assembled && base.join("lora").is_dir()).then(|| base.join("lora")));
        if let Some(dir) = lora {
            links.add("lora/adapter_config.json", &dir.join("adapter_config.json"))?;
            let weights = dir.join("adapter_model.safetensors");
            safetensors_header(&weights)?;
            links.add("lora/adapter_model.safetensors", &weights)?;
        }
        if let Some(p) = &self.loop_adapter {
            ensure!(
                family == Family::Qwen4 && p.is_dir(),
                "loop adapter requires a Qwen4 directory"
            );
        }
        let tokenizer = if let Some(dir) = &self.tokenizer {
            TokenizerSource::Directory(dir.clone())
        } else if let Some(file) = first {
            TokenizerSource::Gguf(file)
        } else if base.join("tokenizer").is_dir() {
            TokenizerSource::Directory(base.join("tokenizer"))
        } else {
            TokenizerSource::Directory(base)
        };
        let record = json!({"version":1,"model":family.name(),"target_format":format,"vision_format":vision,
            "config_sha256":format!("{:x}",Sha256::digest(fs::read(config_file)?)),"files":links.files});
        let bytes = serde_json::to_vec(&record)?;
        let identity = format!("{:x}", Sha256::digest(&bytes));
        fs::write(root.join("model.json"), bytes)?;
        Ok(Assembly {
            directory,
            tokenizer,
            family,
            draft,
            loop_adapter: self.loop_adapter.clone(),
            identity,
            graph_format: format.into(),
            format: if format == "gguf" {
                "gguf"
            } else {
                "safetensors"
            },
            encoding,
            vision: vision.into(),
        })
    }
}

/// Only the engine-owned namespace is passed to the tier's stale-file collector.
/// Persistent slot files use a per-cache 32-byte random key encoded in base64.
pub fn cache_location(root: &Path, identity: &str) -> Result<(PathBuf, PathBuf)> {
    ensure!(
        identity.len() == 64 && identity.bytes().all(|b| b.is_ascii_hexdigit()),
        "bad cache namespace"
    );
    let base = std::path::absolute(root)?.join("bq-v1");
    fs::create_dir_all(&base)?;
    let key = base.join("slots.key");
    if !key.exists() {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes)
            .map_err(|e| anyhow::anyhow!("cache key generation failed: {e}"))?;
        let mut tmp = tempfile::NamedTempFile::new_in(&base)?;
        tmp.write_all(
            base64::engine::general_purpose::STANDARD
                .encode(bytes)
                .as_bytes(),
        )?;
        tmp.as_file().sync_all()?;
        if let Err(e) = tmp.persist_noclobber(&key) {
            if e.error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(e.into());
            }
        }
    }
    ensure!(
        !key.is_symlink() && regular(&key)?.len() == 44,
        "invalid cache key file"
    );
    #[cfg(unix)]
    ensure!(
        key.metadata()?.permissions().mode() & 0o077 == 0,
        "cache key must be private"
    );
    let dir = base.join(identity);
    fs::create_dir_all(&dir)?;
    ensure!(!dir.is_symlink(), "cache namespace must be a directory");
    #[cfg(unix)]
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
    Ok((dir, key))
}

#[cfg(test)]
mod tests;
