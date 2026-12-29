//! Read a local BF16 DFlash2 checkpoint. Foundation only decodes the two small
//! JSON documents; the tensor payload stays mmap-backed and is never parsed as JSON.
use super::weights::file_identity;
use anyhow::{anyhow, ensure, Context, Result};
use bq_tensor::{Kind, Matrix};
use memmap2::Mmap;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::AnyObject;
use objc2_foundation::{
    NSArray, NSData, NSDictionary, NSJSONReadingOptions, NSJSONSerialization, NSNumber, NSString,
};
use std::collections::HashMap;
use std::fs::File;
use std::hash::{DefaultHasher, Hasher};
use std::path::{Path, PathBuf};

struct Json(Retained<AnyObject>);
impl Json {
    fn parse(bytes: &[u8]) -> Result<Self> {
        std::str::from_utf8(bytes)?;
        let obj = NSJSONSerialization::JSONObjectWithData_options_error(
            &NSData::with_bytes(bytes),
            NSJSONReadingOptions::empty(),
        )
        .map_err(|e| anyhow!("invalid JSON: {e:?}"))?;
        Ok(Self(obj))
    }
    fn object(&self) -> Result<&NSDictionary> {
        self.0.downcast_ref().context("expected JSON object")
    }
    fn field(&self, name: &str) -> Result<Self> {
        self.object()?
            .objectForKey(&NSString::from_str(name))
            .map(Self)
            .with_context(|| format!("missing field {name}"))
    }
    fn string(&self) -> Result<String> {
        Ok(self
            .0
            .downcast_ref::<NSString>()
            .context("expected string")?
            .to_string())
    }
    fn number(&self) -> Result<f64> {
        Ok(self
            .0
            .downcast_ref::<NSNumber>()
            .context("expected number")?
            .doubleValue())
    }
    fn array(&self) -> Result<Vec<Self>> {
        Ok(self
            .0
            .downcast_ref::<NSArray>()
            .context("expected array")?
            .to_vec()
            .into_iter()
            .map(Self)
            .collect())
    }
    fn integers(&self) -> Result<Vec<usize>> {
        self.array()?
            .iter()
            .map(|v| {
                let x = v.number()?;
                ensure!(
                    x >= 0.0 && x <= u32::MAX as f64 && x.fract() == 0.,
                    "invalid dimension or offset"
                );
                Ok(x as usize)
            })
            .collect()
    }
    fn strings(&self) -> Result<Vec<String>> {
        self.array()?.iter().map(Self::string).collect()
    }
    fn check(&self, fields: &[(&str, f64)]) -> Result<()> {
        for &(name, expected) in fields {
            ensure!(
                self.field(name)?.number()? == expected,
                "unsupported DFlash2 {name}"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftTarget {
    Qwen4,
    Inkling2Mini,
}

fn inkling_config(c: &Json) -> Result<()> {
    ensure!(
        c.field("dtype")?.string()? == "bfloat16"
            && c.field("hidden_act")?.string()? == "silu"
            && c.field("layer_types")?.strings()? == ["sliding_attention"; 5],
        "expected an Inkling BF16 sliding attention draft"
    );
    c.check(&[
        ("vocab_size", 201024.),
        ("num_target_layers", 48.),
        ("num_hidden_layers", 5.),
        ("intermediate_size", 6912.),
        ("num_attention_heads", 32.),
        ("num_key_value_heads", 8.),
        ("head_dim", 128.),
        ("sliding_window", 2048.),
        ("rms_norm_eps", 1e-6),
        ("attention_bias", 0.),
        ("is_causal", 0.),
    ])?;
    let rope = c.field("rope_parameters")?;
    rope.check(&[("rope_theta", 10000.)])?;
    ensure!(
        rope.field("rope_type")?.string()? == "default",
        "unexpected Inkling draft RoPE"
    );
    let d = c.field("dflash_config")?;
    ensure!(
        d.field("target_layer_ids")?.integers()? == DFlash2::INKLING_VISITS
            && d.field("selector_softcap_mode")?.string()? == "after_correction",
        "unexpected Inkling capture points or selector"
    );
    d.check(&[
        ("block_size", 8.),
        ("mask_token_id", DFlash2::INKLING_MASK as f64),
        ("conv_kernel_size", 2.),
        ("conv_group_size", 16.),
        ("selector_rank", 256.),
        ("selector_top_k", 16.),
        ("final_logit_softcapping", 30.),
    ])
}

fn config(bytes: &[u8]) -> Result<DraftTarget> {
    let c = Json::parse(bytes)?;
    ensure!(
        c.field("architectures")?.strings()? == ["DFlash2DraftModel"],
        "expected DFlash2DraftModel"
    );
    if c.field("hidden_size")?.number()? == 2304. {
        inkling_config(&c)?;
        Ok(DraftTarget::Inkling2Mini)
    } else {
        qwen_config(&c)?;
        Ok(DraftTarget::Qwen4)
    }
}

fn qwen_config(c: &Json) -> Result<()> {
    ensure!(
        c.field("torch_dtype")?.string()? == "bfloat16",
        "expected Qwen4 BF16 draft"
    );
    c.check(&[
        ("hidden_size", 2048.),
        ("vocab_size", 248320.),
        ("draft_vocab_size", 248320.),
        ("num_hidden_layers", 5.),
        ("intermediate_size", 6144.),
        ("rms_norm_eps", 1e-6),
        ("num_attention_heads", 16.),
        ("num_key_value_heads", 2.),
        ("head_dim", 128.),
        ("sliding_window", 2048.),
        ("rope_theta", 1e7),
        ("block_size", 8.),
        ("partial_rotary_factor", 1.),
        ("is_causal", 1.),
        ("rope_is_neox_style", 1.),
        ("has_embed_tokens", 0.),
        ("attention_bias", 0.),
        ("use_gemma_norm", 0.),
    ])?;
    ensure!(
        c.field("hidden_act")?.string()? == "silu"
            && c.field("layer_types")?.strings()? == ["sliding_attention"; 5],
        "invalid draft layers"
    );
    let d = c.field("dflash_config")?;
    ensure!(
        d.field("target_layer_ids")?.integers()? == DFlash2::LAYERS
            && d.field("attention_mode")?.string()? == "gqa",
        "DFlash2 target layers do not match Qwen4-35B-A3B"
    );
    d.check(&[
        ("block_size", 8.),
        ("mask_token_id", DFlash2::MASK as f64),
        ("conv_kernel_size", 2.),
        ("conv_group_size", 16.),
        ("selector_rank", 256.),
        ("selector_top_k", 16.),
        ("output_multiplier", 1.),
        ("attention_sink_bias", 0.),
    ])
}

struct Tensor {
    shape: Vec<usize>,
    range: std::ops::Range<usize>,
}
fn directory(data: &[u8]) -> Result<HashMap<String, Tensor>> {
    let len = usize::try_from(u64::from_le_bytes(
        data.get(..8)
            .context("truncated Safetensors file")?
            .try_into()?,
    ))?;
    ensure!(
        (2..=1_048_576).contains(&len) && len <= data.len() - 8,
        "invalid Safetensors header length"
    );
    let start = 8 + len;
    let root = Json::parse(&data[8..start])?;
    let mut tensors = HashMap::new();
    let mut ranges = Vec::new();
    for key in root.object()?.keys() {
        let name = Json(key).string()?;
        if name == "__metadata__" {
            continue;
        }
        let v = root.field(&name)?;
        ensure!(
            v.field("dtype")?.string()? == "BF16",
            "{name}: expected BF16"
        );
        let shape = v.field("shape")?.integers()?;
        let offsets = v.field("data_offsets")?.integers()?;
        ensure!(
            (1..=3).contains(&shape.len()) && !shape.contains(&0) && offsets.len() == 2,
            "{name}: invalid Safetensors shape or offsets"
        );
        let len = shape
            .iter()
            .try_fold(2usize, |n, &d| n.checked_mul(d))
            .context("tensor size overflow")?;
        let (lo, hi) = (offsets[0], offsets[1]);
        ensure!(
            lo.checked_add(len) == Some(hi) && hi <= data.len() - start,
            "{name}: invalid tensor bounds"
        );
        ranges.push((lo, hi));
        tensors.insert(
            name,
            Tensor {
                shape,
                range: start + lo..start + hi,
            },
        );
    }
    ranges.sort_unstable();
    let mut end = 0;
    for (lo, hi) in ranges {
        ensure!(lo == end, "overlap or gap in Safetensors");
        end = hi;
    }
    ensure!(
        end != 0 && start + end == data.len(),
        "missing tensor data or trailing bytes"
    );
    Ok(tensors)
}

pub struct DFlash2 {
    target: DraftTarget,
    data: Mmap,
    tensors: HashMap<String, Tensor>,
    identity: u64,
}
impl DFlash2 {
    pub const INKLING_VISITS: [usize; 4] = [5, 23, 41, 48];
    pub const INKLING_MASK: u32 = 200056;
    pub fn target(&self) -> DraftTarget {
        self.target
    }
    pub const LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
    pub const MASK: u32 = 248077;
    /// Conventional offline bundles: model.gguf + draft/, or target/*.gguf + ../draft/.
    pub fn discover(model: &Path) -> Option<PathBuf> {
        let parent = model.parent()?;
        let adjacent = parent.join("draft");
        if adjacent.is_dir() {
            return Some(adjacent);
        }
        if parent.file_name()? == "target" {
            let sibling = parent.parent()?.join("draft");
            if sibling.is_dir() {
                return Some(sibling);
            }
        }
        None
    }
    pub fn open(path: &Path) -> Result<Self> {
        let payload = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_owned()
        };
        let cfg = payload.with_file_name("config.json");
        let mut key = DefaultHasher::new();
        for p in [&cfg, &payload] {
            file_identity(p, &mut key).with_context(|| format!("opening {}", p.display()))?;
        }
        ensure!(
            cfg.metadata()?.is_file() && cfg.metadata()?.len() <= 1_048_576,
            "invalid draft config file"
        );
        let file = File::open(&payload)?;
        ensure!(
            file.metadata()?.is_file(),
            "expected regular Safetensors file"
        );
        // SAFETY: like the GGUF shards, the draft must be immutable while mapped.
        let data = unsafe { Mmap::map(&file) }?;
        let (target, tensors) = autoreleasepool(|_| -> Result<_> {
            let target = config(&std::fs::read(&cfg)?).context("validating DFlash2 config")?;
            Ok((target, directory(&data)?))
        })?;
        Ok(Self {
            target,
            data,
            tensors,
            identity: key.finish(),
        })
    }
    pub fn identity(&self) -> u64 {
        self.identity
    }
    /// Safetensors dimensions are outermost first, the reverse of GGUF.
    pub fn tensor(&self, key: &str, shape: &[usize]) -> Result<Matrix<'_>> {
        let t = self
            .tensors
            .get(key)
            .with_context(|| format!("missing DFlash2 tensor {key}"))?;
        ensure!(
            t.shape == shape,
            "{key}: expected {shape:?}, got {:?}",
            t.shape
        );
        let cols = shape[shape.len() - 1];
        Matrix::new(
            &self.data[t.range.clone()],
            Kind::BF16,
            cols,
            t.range.len() / 2 / cols,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(header: &str, n: usize) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.resize(bytes.len() + n, 0);
        bytes
    }
    #[test]
    fn rejects_truncated_misaligned_or_incompatible_drafts() {
        let h = r#"{"x":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#;
        let f = fixture(h, 12);
        for i in 0..f.len() {
            assert!(directory(&f[..i]).is_err());
        }
        assert_eq!(directory(&f).unwrap()["x"].shape, [2, 3]);
        assert!(directory(&fixture(&h.replace("BF16", "F16"), 12)).is_err());
        assert!(directory(&fixture(&h.replace("0,12", "2,14"), 14)).is_err());
        assert!(directory(&fixture(&h.replace("2,3", "2,-1"), 12)).is_err());
        assert!(config(br#"{"architectures":["Other"]}"#).is_err());
    }
}
