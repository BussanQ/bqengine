//! Reuse the model's original tokenization of completed assistant frames.
//! A match is scoped to the preceding conversation and its cache salt.
//! Tool results and ordinary user text are never substituted.
use super::{Codec, Family, Hash, Prompts};
use anyhow::Result;
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, sync::Arc};

const LIMIT: usize = 32 << 20;
const OVERHEAD: usize = 128;

#[derive(Default)]
pub(super) struct Turns {
    parts: VecDeque<(Hash, Arc<[u32]>)>,
    bytes: usize,
}
impl Turns {
    pub(super) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
    fn insert(&mut self, key: Hash, ids: &[u32]) {
        let bytes = OVERHEAD + ids.len() * 4;
        if ids.is_empty() || bytes > LIMIT {
            return;
        }
        if let Some(i) = self.parts.iter().position(|p| p.0 == key) {
            self.remove(i);
        }
        while self.bytes + bytes > LIMIT || self.parts.len() >= 4096 {
            self.remove(0);
        }
        self.parts.push_back((key, Arc::from(ids)));
        self.bytes += bytes;
    }
    fn remove(&mut self, i: usize) {
        let (_, ids) = self.parts.remove(i).unwrap();
        self.bytes -= ids.len() * 4 + OVERHEAD;
    }
    fn take_copy(&mut self, key: Hash) -> Option<Arc<[u32]>> {
        let i = self.parts.iter().rposition(|p| p.0 == key)?;
        let entry = self.parts.remove(i)?;
        let result = entry.1.clone();
        self.parts.push_back(entry);
        Some(result)
    }
}

pub struct OpenTurn {
    before: Sha256,
    ids: Vec<u32>,
}
impl OpenTurn {
    pub fn extend(&mut self, ids: &[u32]) {
        if self.ids.len() <= LIMIT / 4 {
            self.ids.extend_from_slice(ids);
        }
    }
}

struct Format {
    open: &'static str,
    first: &'static str,
    close: &'static str,
    split: &'static str,
}
fn format(f: Family) -> Option<Format> {
    if f == Family::Inkling {
        Some(Format {
            open: "<|message_model|>",
            first: "<|message_model|>",
            close: "<|content_model_end_sampling|>",
            split: "<|message_model|>",
        })
    } else if f.is_qwen() {
        Some(Format {
            open: "<|im_start|>assistant",
            first: "<|im_start|>",
            close: "<|im_end|>",
            split: "<tool_call>",
        })
    } else {
        None
    }
}

// Preserve user-facing text byte for byte. Only the JSON envelope of a
// native tool frame is insensitive to field order and separator spacing.
fn key(before: &Sha256, raw: &str) -> Hash {
    let mut hash = before.clone();
    hash.update([0xff]);
    if let Some((head, body)) = raw
        .strip_prefix("<|message_model|>")
        .and_then(|s| s.split_once("<|content_invoke_tool_json|>"))
    {
        if let Some(json) = body.strip_suffix("<|end_message|>") {
            if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(json) {
                value.sort_all_objects();
                hash.update([1]);
                hash.update(head);
                hash.update([0xff]);
                hash.update(value.to_string());
                return hash.finalize().into();
            }
        }
    }
    hash.update([0]);
    hash.update(raw);
    hash.finalize().into()
}

impl Prompts {
    pub(crate) fn open(
        &self,
        codec: &Codec,
        text: &str,
        ids: &[u32],
        salt: &str,
    ) -> Option<OpenTurn> {
        let fmt = format(codec.family)?;
        let mut before = Sha256::new();
        before.update(Sha256::digest(salt.as_bytes()));
        let lead = if codec.family == Family::Inkling {
            before.update(text);
            vec![]
        } else {
            let (prior, tail) = text.rsplit_once(fmt.open)?;
            if tail.contains(fmt.close) {
                return None;
            }
            let marker = codec.token_id(fmt.first)?;
            let at = ids.iter().rposition(|id| *id == marker)?;
            before.update(prior);
            ids[at..].to_vec()
        };
        Some(OpenTurn { before, ids: lead })
    }

    pub(super) fn reuse(
        &self,
        codec: &Codec,
        salt: Hash,
        text: &str,
        at: &mut usize,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let Some(fmt) = format(codec.family) else {
            return Ok(());
        };
        let mut hashed = 0;
        let mut prefix = Sha256::new();
        prefix.update(salt);
        let mut scan = *at;
        while let Some(i) = text[scan..].find(fmt.open) {
            let first = scan + i;
            let Some(n) = text[first..].find(fmt.close) else {
                break;
            };
            let end = first + n;
            scan = end + fmt.close.len();
            prefix.update(&text.as_bytes()[hashed..first]);
            hashed = first;
            let mut before = prefix.clone();
            let mut start = first;
            for stop in text[first..end]
                .match_indices(fmt.split)
                .map(|(i, _)| first + i)
                .chain([end])
            {
                if stop == start {
                    continue;
                }
                let digest = key(&before, &text[start..stop]);
                before.update(digest);
                let hit = {
                    let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                    let result = cache.turns.take_copy(digest);
                    if let Some(saved) = &result {
                        cache.stats.generated_tokens += saved.len() as u64;
                    }
                    result
                };
                if let Some(saved) = hit {
                    ids.extend(self.tokens(codec, &text[*at..start])?);
                    ids.extend_from_slice(&saved);
                    *at = stop;
                }
                start = stop;
            }
        }
        Ok(())
    }
}

impl Codec {
    pub fn keep_turn(&self, mut turn: OpenTurn) {
        let Some(fmt) = format(self.family) else {
            return;
        };
        if turn.ids.last().is_some_and(|id| self.is_stop(*id)) {
            turn.ids.pop();
        }
        if turn.ids.is_empty()
            || turn.ids.len() > LIMIT / 4
            || turn.ids.first().copied() != self.token_id(fmt.first)
        {
            return;
        }
        let Some(split) = self.token_id(fmt.split) else {
            return;
        };
        let mut start = 0;
        for end in turn
            .ids
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(i, &id)| (id == split).then_some(i))
            .chain([turn.ids.len()])
        {
            let ids = &turn.ids[start..end];
            let Ok(raw) = self.decode(ids) else {
                return;
            };
            // A literal spelling of a control token does not match a frame.
            if raw.contains(char::REPLACEMENT_CHARACTER) || raw.contains(&self.prompts.separator) {
                return;
            }
            let mut controls = ids.iter().copied().filter(|&id| self.is_control(id));
            for m in self.prompts.markers.find_iter(&raw) {
                let Some(&id) = self.prompts.ids.get(m.pattern().as_usize()) else {
                    continue;
                };
                if self.is_control(id) && controls.next() != Some(id) {
                    return;
                }
            }
            if controls.next().is_some() {
                return;
            }
            let digest = key(&turn.before, &raw);
            turn.before.update(digest);
            self.prompts
                .cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .turns
                .insert(digest, ids);
            start = end;
        }
    }
}
