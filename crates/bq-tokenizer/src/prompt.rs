// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 server/tokenization.py and server/replies.py.
//! Only template-authored markers may become control tokens. Prompt caches
//! are scoped to one tokenizer and partitioned by the caller's cache salt.
use crate::Codec;
use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{anyhow, Result};
use bq_core::Family;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashSet, VecDeque},
    sync::{Arc, Mutex, OnceLock},
};
mod turns;
pub use turns::OpenTurn;
type Hash = [u8; 32];

#[derive(Clone, Copy, Default)]
pub struct PromptStats {
    pub prefix_tokens: u64,
    pub generated_tokens: u64,
}

struct Prefix {
    salt: Hash,
    // Both byte offsets and token counts are cut after a native marker.
    text: Arc<str>,
    ids: Arc<[u32]>,
    cuts: Vec<(usize, usize)>,
}

impl Prefix {
    fn bytes(&self) -> usize {
        self.text.len() + self.ids.len() * 4 + self.cuts.len() * 16 + 128
    }
    fn shared(&self, text: &str) -> (usize, usize) {
        if text.starts_with(self.text.as_ref()) {
            return (self.text.len(), self.ids.len());
        }
        let bytes = self
            .text
            .bytes()
            .zip(text.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        let n = self.cuts.partition_point(|&(at, _)| at <= bytes);
        if n == 0 {
            (0, 0)
        } else {
            self.cuts[n - 1]
        }
    }
}

#[derive(Default)]
struct Cache {
    prefixes: VecDeque<Prefix>,
    used: usize,
    turns: turns::Turns,
    stats: PromptStats,
}
impl Cache {
    fn lookup(&mut self, salt: Hash, text: &str) -> Option<(usize, usize, Arc<[u32]>)> {
        let (i, (end, n)) = self
            .prefixes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.salt == salt)
            .map(|(i, p)| (i, p.shared(text)))
            .filter(|(_, pair)| pair.0 > 0)
            .max_by_key(|(_, pair)| pair.0)?;
        let prefix = self.prefixes.remove(i)?;
        let ids = Arc::clone(&prefix.ids);
        self.prefixes.push_back(prefix);
        self.stats.prefix_tokens += n as u64;
        Some((end, n, ids))
    }
    fn remember(&mut self, prefix: Prefix, limit: usize, budget: usize) {
        let bytes = prefix.bytes();
        if bytes > budget {
            return;
        }
        if let Some(i) = self
            .prefixes
            .iter()
            .position(|p| p.salt == prefix.salt && prefix.text.starts_with(p.text.as_ref()))
        {
            self.used -= self.prefixes.remove(i).unwrap().bytes();
        }
        while self.prefixes.len() >= limit || self.used + bytes > budget {
            self.used -= self.prefixes.pop_front().unwrap().bytes();
        }
        self.used += bytes;
        self.prefixes.push_back(prefix);
    }
}

use tokenizers::Tokenizer;

pub(crate) struct Prompts {
    cache: Mutex<Cache>,
    limit: usize,
    budget: usize,
    separator: String,
    markers: AhoCorasick,
    ids: Vec<u32>,
    prefixes: HashSet<String>,
    longest: usize,
    plain: OnceLock<Tokenizer>,
}

impl Prompts {
    pub fn new(added: impl Iterator<Item = (u32, String)>, family: Family) -> Result<Self> {
        let (ids, mut words): (Vec<_>, Vec<_>) = added.unzip();
        let mut prefixes = HashSet::new();
        if family == Family::Muse {
            for word in ["<|", "<image>", "<video>"] {
                if !words.iter().any(|s| s == word) {
                    words.push(word.into());
                }
            }
        }
        let mut longest = 0;
        for s in &words {
            // Limit work on unusual, very long tokens. Whole matches are
            // always quoted regardless of their length.
            for (n, _) in s.char_indices().skip(1).take(128) {
                prefixes.insert(s[..n].to_owned());
                longest = longest.max(n);
            }
        }
        let markers = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&words)?;
        let random = getrandom::u64().map_err(|e| anyhow!("prompt marker: {e}"))?;
        Ok(Self {
            cache: Mutex::default(),
            limit: 16,
            budget: 96 << 20,
            separator: format!("__bq_{random:016x}__"),
            markers,
            ids,
            prefixes,
            longest,
            plain: OnceLock::new(),
        })
    }
    fn protect(&self, s: &mut String) {
        if s.contains('\0') {
            *s = s.replace('\0', "\u{fffd}");
        }
        let mut last = 0;
        let mut out = String::new();
        let mut mark = |at: usize| {
            let cut = at + s[at..].chars().next().unwrap().len_utf8();
            out.push_str(&s[last..cut]);
            out.push_str(&self.separator);
            last = cut;
        };
        let mut end = 0;
        for m in self.markers.find_iter(s.as_bytes()) {
            mark(m.start());
            end = m.end();
        }
        // A template can complete a partial special token after a value.
        let from = end.max(s.len().saturating_sub(self.longest));
        for at in from..s.len() {
            if s.is_char_boundary(at) && self.prefixes.contains(&s[at..]) {
                mark(at);
                break;
            }
        }
        if last > 0 {
            out.push_str(&s[last..]);
            *s = out;
        }
    }
    pub fn quote(&self, value: &mut Value) {
        match value {
            Value::String(s) => self.protect(s),
            Value::Array(values) => values.iter_mut().for_each(|v| self.quote(v)),
            Value::Object(fields) => {
                for (mut key, mut value) in std::mem::take(fields) {
                    self.protect(&mut key);
                    self.quote(&mut value);
                    fields.insert(key, value);
                }
            }
            _ => (),
        }
    }
    fn tokens(&self, codec: &Codec, text: &str) -> Result<Vec<u32>> {
        if !text.contains(&self.separator) {
            return codec.encode(text);
        }
        let plain = self.plain.get_or_init(|| {
            let t = &codec.tokenizer;
            let mut plain = Tokenizer::new(t.get_model().clone());
            plain.with_normalizer(t.get_normalizer().cloned());
            plain.with_pre_tokenizer(t.get_pre_tokenizer().cloned());
            plain
        });
        let mut tokens = vec![];
        let mut pos = 0;
        let ordinary = |s: &str, ids: &mut Vec<u32>| -> Result<()> {
            if !s.is_empty() {
                let clean = s.replace(&self.separator, "");
                let encoded = plain
                    .encode(clean.as_str(), false)
                    .map_err(|e| anyhow!(e.to_string()))?;
                ids.extend_from_slice(encoded.get_ids());
            }
            Ok(())
        };
        for m in self.markers.find_iter(text) {
            if let Some(&id) = self.ids.get(m.pattern().as_usize()) {
                ordinary(&text[pos..m.start()], &mut tokens)?;
                tokens.push(id);
                pos = m.end();
            }
        }
        ordinary(&text[pos..], &mut tokens)?;
        Ok(tokens)
    }
    pub fn encode(
        &self,
        codec: &Codec,
        text: &str,
        salt: &str,
        boundary: &str,
    ) -> Result<Vec<u32>> {
        let salt = Sha256::digest(salt.as_bytes()).into();
        let cut = text.rfind(boundary).map_or(0, |at| at + boundary.len());
        let marker = codec.token_id(boundary).filter(|&id| codec.is_control(id));
        let cacheable = cut >= 4096 && marker.is_some();
        let (cached, turns) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let prefix = if cacheable {
                cache.lookup(salt, &text[..cut])
            } else {
                None
            };
            (prefix, !cache.turns.is_empty())
        };
        let (mut at, mut ids) =
            cached.map_or_else(|| (0, vec![]), |(end, n, ids)| (end, ids[..n].to_vec()));
        let known = at;
        if turns {
            self.reuse(codec, salt, text, &mut at, &mut ids)?;
        }
        if cacheable && known < cut && at <= cut {
            ids.extend(self.tokens(codec, &text[at..cut])?);
            at = cut;
            let cuts = text[..cut]
                .match_indices(boundary)
                .map(|(i, _)| i + boundary.len())
                .zip(
                    ids.iter()
                        .enumerate()
                        .filter(|(_, id)| Some(**id) == marker)
                        .map(|(i, _)| i + 1),
                )
                .collect::<Vec<_>>();
            if cuts.last() == Some(&(cut, ids.len())) {
                let prefix = Prefix {
                    salt,
                    text: Arc::from(&text[..cut]),
                    ids: Arc::from(&ids[..]),
                    cuts,
                };
                self.cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remember(prefix, self.limit, self.budget);
            }
        }
        ids.extend(self.tokens(codec, &text[at..])?);
        Ok(ids)
    }
}
impl Codec {
    pub fn configure_prompt_cache(&mut self, context: usize, lanes: usize) {
        self.prompts.limit = 4 * lanes.max(1);
        self.prompts.budget = context.clamp(1, 1048576) * 4 * 24;
    }
    pub fn prompt_stats(&self) -> PromptStats {
        self.prompts
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
    }
    pub fn clear_prompt_cache(&self) {
        *self.prompts.cache.lock().unwrap_or_else(|e| e.into_inner()) = Cache::default();
    }
}
