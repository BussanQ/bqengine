// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, install/gguf.py (byte split profiles). See THIRD_PARTY_NOTICES.md.
use crate::{alphabet, template::Template};
use ahash::AHashMap;
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use bq_core::Family;
use bq_formats::Gguf;
use serde_json::{json, Value};
use std::{collections::HashSet, fs, path::Path};
use tokenizers::{
    models::bpe::BPE,
    normalizers::unicode::NFC,
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
    AddedToken, SplitDelimiterBehavior, Tokenizer,
};

// Profiles in install/gguf.py, from the models' byte-level tokenizers.
const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const CASES: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn err(e: tokenizers::Error) -> anyhow::Error {
    anyhow!(e.to_string())
}

fn profile(pre: &str) -> Result<Vec<String>> {
    Ok(match pre {
        "qwen35" | "qwen4" => vec![QWEN.into()],
        "inkling2" | "llama4" => vec![format!(
            r"{CASES}|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )],
        "flint" => vec![
            r"\p{N}{1,3}".into(),
            "[一-龥぀-ゟ゠-ヿ]+".into(),
            format!(r"{CASES}| ?[\p{{P}}\p{{S}}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        ],
        "tekken-num3" => vec![TEKKEN.into()],
        _ => bail!("unsupported tokenizer profile {pre}"),
    })
}

fn byte_bpe(
    pre: &str,
    vocab: AHashMap<String, u32>,
    merges: Vec<(String, String)>,
    added: Vec<AddedToken>,
) -> Result<Tokenizer> {
    ensure!(
        alphabet()
            .keys()
            .all(|c| vocab.contains_key(&c.to_string())),
        "missing BPE byte"
    );
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(matches!(pre, "qwen4" | "inkling2" | "tekken-num3"))
        .build()
        .map_err(err)?;
    let mut tok = Tokenizer::new(model);
    if pre == "qwen35" {
        tok.with_normalizer(Some(NFC));
    }
    let mut splitters = vec![];
    for pattern in profile(pre)? {
        splitters.push(
            Split::new(
                SplitPattern::Regex(pattern),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(err)?
            .into(),
        );
    }
    splitters.push(ByteLevel::new(false, false, false).into());
    tok.with_pre_tokenizer(Some(Sequence::new(splitters)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_tokens(&added);
    Ok(tok)
}

fn bounded(path: &Path, limit: u64) -> Result<String> {
    let m = path
        .metadata()
        .with_context(|| format!("opening {}", path.display()))?;
    ensure!(
        m.is_file() && m.len() <= limit,
        "invalid or excessive tokenizer file"
    );
    Ok(fs::read_to_string(path)?)
}

fn token_name(v: &Value) -> Option<&str> {
    v.as_str().or_else(|| v.get("content")?.as_str())
}

fn tiktoken(path: &Path, config: &Value) -> Result<Tokenizer> {
    // Reconstruct all decomposition pairs in rank order, including alternate
    // binary splits of the same ranked token. No remote tokenizer code runs.
    let mut letters = ['\0'; 256];
    for (c, b) in alphabet() {
        letters[b as usize] = c;
    }
    let mut ranks = AHashMap::new();
    let mut entries = Vec::new();
    for line in bounded(path, 128 << 20)?.lines() {
        let (s, id) = line.split_once(' ').context("invalid tiktoken row")?;
        let bytes = base64::engine::general_purpose::STANDARD.decode(s)?;
        let id: u32 = id.trim().parse()?;
        ensure!(
            !bytes.is_empty() && bytes.len() <= 4096 && id < 1_000_000,
            "invalid tiktoken rank"
        );
        let token = bytes
            .iter()
            .map(|&b| letters[b as usize])
            .collect::<String>();
        ensure!(
            ranks.insert(token.clone(), id).is_none(),
            "duplicate tiktoken text"
        );
        entries.push((id, token));
    }
    entries.sort_unstable();
    let mut merges = Vec::new();
    let mut ids = HashSet::new();
    for (id, t) in entries {
        ensure!(ids.insert(id), "duplicate tiktoken id");
        for (i, _) in t.char_indices().skip(1) {
            let (a, b) = t.split_at(i);
            if ranks.get(a).is_some_and(|v| *v < id) && ranks.get(b).is_some_and(|v| *v < id) {
                merges.push((a.into(), b.into()));
            }
        }
    }
    let controls = config["added_tokens_decoder"].as_object().context(
        "tiktoken.model needs added_tokens_decoder or a local tokenizer-compat/ directory",
    )?;
    let mut added = vec![];
    for (id, token) in controls {
        let name = token_name(token).context("invalid control token")?;
        let id = id.parse()?;
        ensure!(
            ids.insert(id) && ranks.insert(name.to_owned(), id).is_none(),
            "duplicate special token"
        );
        added.push(
            AddedToken::from(name, token["special"].as_bool().unwrap_or(true)).normalized(false),
        );
    }
    byte_bpe("qwen4", ranks, merges, added)
}

/// Shared byte-level tokenizer with immutable template and exact token pieces.
/// The padded output head can have more rows than there are defined tokens.
pub struct Codec {
    pub family: Family,
    pub(crate) template: Template,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) prompts: crate::prompt::Prompts,
    pieces: Vec<Vec<u8>>,
    control: HashSet<u32>,
    stops: Vec<u32>,
    eos: u32,
    bos: Option<u32>,
}

impl Codec {
    pub fn gguf<T: AsRef<[u8]>>(file: &Gguf<T>, family: Family, stops: &[u32]) -> Result<Self> {
        let pre = file.text("tokenizer.ggml.pre")?;
        ensure!(
            file.text("tokenizer.ggml.model")? == "gpt2"
                && (pre != "llama4" || family == Family::Muse),
            "unsupported GGUF tokenizer"
        );
        let tokens = file.strings("tokenizer.ggml.tokens")?;
        let kinds = file.integers("tokenizer.ggml.token_type")?;
        ensure!(tokens.len() == kinds.len(), "wrong token type count");
        let mut vocab = AHashMap::with_capacity(tokens.len());
        let mut added = vec![];
        for (i, (&name, &kind)) in tokens.iter().zip(&kinds).enumerate() {
            ensure!(
                !name.is_empty()
                    && matches!(kind, 1 | 3 | 4 | 5)
                    && vocab.insert(name.to_string(), i as u32).is_none(),
                "invalid GGUF token {i}"
            );
            if kind == 3 || kind == 4 {
                added.push(AddedToken::from(name, kind == 3).normalized(false));
            }
        }
        let mut merges = vec![];
        for s in file.strings("tokenizer.ggml.merges")? {
            let (a, b) = s.split_once(' ').context("invalid BPE pair")?;
            ensure!(!b.contains(' '), "invalid BPE pair");
            merges.push((a.into(), b.into()));
        }
        let mut cfg = json!({});
        for (name, key) in [
            ("bos_token", "bos"),
            ("eos_token", "eos"),
            ("pad_token", "padding"),
        ] {
            let k = format!("tokenizer.ggml.{key}_token_id");
            if file.has(&k) {
                let id: usize = file.integer(&k)?.try_into()?;
                cfg[name] = (*tokens.get(id).context("invalid special token id")?).into();
            }
        }
        let bos = "tokenizer.ggml.add_bos_token";
        let eos = "tokenizer.ggml.add_eos_token";
        ensure!(
            !file.has(eos) || file.integer(eos)? == 0,
            "automatic GGUF EOS insertion unsupported"
        );
        cfg["add_bos_token"] = (file.has(bos) && file.integer(bos)? == 1).into();
        let source = file
            .has("tokenizer.chat_template")
            .then(|| file.text("tokenizer.chat_template"))
            .transpose()?;
        Self::make(
            byte_bpe(pre, vocab, merges, added)?,
            cfg,
            source,
            family,
            stops,
        )
    }

    pub fn directory(folder: &Path, family: Family, stops: &[u32]) -> Result<Self> {
        let folder = if folder.is_file() {
            folder.parent().context("tokenizer folder missing")?
        } else {
            folder
        };
        let compat = folder.join("tokenizer-compat");
        let base =
            if !folder.join("tokenizer.json").exists() && compat.join("tokenizer.json").exists() {
                &compat
            } else {
                folder
            };
        let config_file = base.join("tokenizer_config.json");
        let cfg: Value = if config_file.exists() {
            serde_json::from_str(&bounded(&config_file, 32 << 20)?)?
        } else {
            json!({})
        };
        let file = base.join("tokenizer.json");
        let tok = if file.is_file() {
            ensure!(
                file.metadata()?.len() <= 256 << 20,
                "excessive tokenizer.json"
            );
            Tokenizer::from_file(file).map_err(err)?
        } else if family == Family::Qwen4 {
            tiktoken(&base.join("tiktoken.model"), &cfg)?
        } else {
            bail!("missing tokenizer.json in {}", base.display())
        };
        let jinja = [
            folder.join("chat_template.jinja"),
            base.join("chat_template.jinja"),
        ]
        .into_iter()
        .find(|p| p.is_file());
        let text = jinja.map(|p| bounded(&p, 2 << 20)).transpose()?;
        let template = text
            .as_deref()
            .or_else(|| cfg["chat_template"].as_str())
            .or_else(|| {
                cfg["chat_template"]
                    .as_array()?
                    .iter()
                    .find(|s| s["name"] == "default")?["template"]
                    .as_str()
            })
            .or_else(|| cfg["chat_template"]["default"].as_str());
        let source = template.map(str::to_owned);
        Self::make(tok, cfg, source.as_deref(), family, stops)
    }

    fn make(
        mut tokenizer: Tokenizer,
        mut cfg: Value,
        source: Option<&str>,
        family: Family,
        stops: &[u32],
    ) -> Result<Self> {
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(err)?;
        let tokens = tokenizer.get_vocab(true);
        let added = tokenizer.get_added_tokens_decoder();
        let size = tokens
            .values()
            .max()
            .context("empty tokenizer")?
            .checked_add(1)
            .context("token id overflow")?;
        ensure!(size <= 1_000_000, "tokenizer vocabulary too large");
        let mut pieces = vec![Vec::new(); size as usize];
        let mut control = HashSet::new();
        let map = alphabet();
        for (text, id) in &tokens {
            let slot = &mut pieces[*id as usize];
            ensure!(
                slot.is_empty() && !text.is_empty(),
                "empty or duplicate token id {id}"
            );
            if let Some(t) = added.get(id) {
                if t.special {
                    control.insert(*id);
                }
                *slot = t.content.as_bytes().to_vec();
            } else {
                *slot = text
                    .chars()
                    .map(|c| map.get(&c).copied())
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_else(|| text.as_bytes().to_vec());
            }
        }
        let eos = token_name(&cfg["eos_token"])
            .and_then(|s| tokenizer.token_to_id(s))
            .or_else(|| stops.first().copied())
            .context("missing EOS")?;
        ensure!(
            stops.contains(&eos)
                && stops
                    .iter()
                    .all(|&i| pieces.get(i as usize).is_some_and(|v| !v.is_empty())),
            "tokenizer and target stop tokens disagree"
        );
        for &id in stops {
            control.insert(id);
        }
        let bos = if cfg["add_bos_token"] == true {
            Some(
                tokenizer
                    .token_to_id(token_name(&cfg["bos_token"]).context("missing BOS token")?)
                    .context("unknown BOS token")?,
            )
        } else {
            None
        };
        for key in ["bos_token", "eos_token", "pad_token", "unk_token"] {
            cfg[key] = token_name(&cfg[key]).unwrap_or_default().into();
        }
        if cfg["eos_token"] == "" {
            cfg["eos_token"] = tokenizer.id_to_token(eos).unwrap().into();
        }
        let template = Template::new(family, source, &cfg)?;
        let prompts =
            crate::prompt::Prompts::new(added.into_iter().map(|(i, t)| (i, t.content)), family)?;
        Ok(Self {
            prompts,
            family,
            template,
            tokenizer,
            pieces,
            control,
            stops: stops.to_vec(),
            eos,
            bos,
        })
    }

    pub fn encode(&self, s: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(s, false)
            .map_err(err)?
            .get_ids()
            .to_vec())
    }
    pub fn prompt(&self, s: &str) -> Result<Vec<u32>> {
        let mut ids = self.encode(s)?;
        if let Some(bos) = self.bos {
            ids.insert(0, bos);
        }
        Ok(ids)
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = vec![];
        for &id in ids {
            bytes.extend_from_slice(self.piece(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.tokenizer.token_to_id(s)
    }
    pub fn piece(&self, id: u32) -> Result<&[u8]> {
        self.pieces
            .get(id as usize)
            .filter(|p| !p.is_empty())
            .map(Vec::as_slice)
            .with_context(|| format!("undefined token {id}"))
    }
    pub fn is_control(&self, id: u32) -> bool {
        self.control.contains(&id)
    }
    pub fn eos(&self) -> u32 {
        self.eos
    }
    pub fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn six_profiles_are_byte_complete() {
        for pre in [
            "qwen35",
            "qwen4",
            "inkling2",
            "llama4",
            "tekken-num3",
            "flint",
        ] {
            let vocab = alphabet()
                .into_iter()
                .map(|(c, b)| (c.to_string(), b as u32))
                .collect();
            let tok = byte_bpe(pre, vocab, vec![], vec![]).unwrap();
            let s = "Engine 你好ß! 123456789";
            let ids = tok.encode(s, false).unwrap();
            assert_eq!(ids.get_ids(), s.bytes().map(u32::from).collect::<Vec<_>>());
        }
    }
}
