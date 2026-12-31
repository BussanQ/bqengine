//! Byte BPE for Qwen4 and Inkling GGUF. Control tokens are inserted by the template, not user text.
use anyhow::{ensure, Context, Result};
use bq_formats::Gguf;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub struct Tokenizer {
    pieces: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
    merges: HashMap<(u32, u32), (usize, u32)>,
    bytes: [u32; 256],
    special: HashMap<String, u32>,
    eos: u32,
    inkling: bool,
}

fn alphabet() -> HashMap<char, u8> {
    let mut other = 256;
    (0u8..=255)
        .map(|b| {
            let c = if matches!(b,33..=126|161..=172|174..=255) {
                char::from(b)
            } else {
                other += 1;
                char::from_u32(other - 1).unwrap()
            };
            (c, b)
        })
        .collect()
}

impl Tokenizer {
    pub fn load(file: &Gguf) -> Result<Self> {
        let pre = file.text("tokenizer.ggml.pre")?;
        let inkling = pre == "inkling2" && file.architecture.as_deref() == Some("inkling2_loop");
        ensure!(
            file.text("tokenizer.ggml.model")? == "gpt2" && (pre == "qwen4" || inkling),
            "expected Qwen4 or Inkling 2 byte BPE"
        );
        let tokens = file.strings("tokenizer.ggml.tokens")?;
        let kinds = file.integers("tokenizer.ggml.token_type")?;
        ensure!(tokens.len() == kinds.len(), "wrong token type count");
        let eos = u32::try_from(file.integer("tokenizer.ggml.eos_token_id")?)?;
        let map = alphabet();
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut special = HashMap::new();
        let mut lookup = HashMap::with_capacity(tokens.len());
        for (i, (&token, &kind)) in tokens.iter().zip(&kinds).enumerate() {
            let id = i as u32;
            if kind == 1 {
                let data = token
                    .chars()
                    .map(|c| map.get(&c).copied().context("invalid GPT2 byte"))
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    !data.is_empty() && ids.insert(data.clone(), id).is_none(),
                    "empty or duplicate token {id}"
                );
                pieces.push(data);
                lookup.insert(token, id);
            } else {
                special.insert(token.to_owned(), id);
                pieces.push(token.as_bytes().to_vec());
            }
        }
        let mut bytes = [0; 256];
        for (b, id) in bytes.iter_mut().enumerate() {
            *id = *ids.get(&[b as u8][..]).context("missing byte token")?;
        }
        let mut merges = HashMap::new();
        for (rank, line) in file
            .strings("tokenizer.ggml.merges")?
            .into_iter()
            .enumerate()
        {
            let (left, right) = line.split_once(' ').context("invalid BPE merge")?;
            let (&a, &b) = lookup
                .get(left)
                .zip(lookup.get(right))
                .context("unknown BPE pair")?;
            let &out = lookup
                .get(format!("{left}{right}").as_str())
                .context("missing merged token")?;
            merges.entry((a, b)).or_insert((rank, out));
        }
        ensure!(
            special.get(if inkling {
                "<|content_model_end_sampling|>"
            } else {
                "<|im_end|>"
            }) == Some(&eos),
            "unexpected end of generation token"
        );
        Ok(Self {
            pieces,
            ids,
            merges,
            bytes,
            special,
            eos,
            inkling,
        })
    }
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
    pub fn is_stop(&self, id: u32) -> bool {
        id == self.eos || self.special.get("<|endoftext|>") == Some(&id)
    }
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut data = vec![];
        for &id in tokens {
            data.extend_from_slice(self.pieces.get(id as usize).context("token out of range")?);
        }
        Ok(String::from_utf8_lossy(&data).into_owned())
    }
    /// Inkling can emit separate thinking and text frames even at effort
    /// zero. Keep the raw decoder intact for token traces and completions.
    pub fn chat_reply(&self, tokens: &[u32]) -> Result<String> {
        if !self.inkling {
            return self.decode(tokens);
        }
        let marker = |name: &str| {
            self.special
                .get(name)
                .copied()
                .with_context(|| format!("missing {name}"))
        };
        let start = marker("<|message_model|>")?;
        let body = marker("<|content_text|>")?;
        let end = marker("<|end_message|>")?;
        let mut reply = String::new();
        for segment in tokens.split(|&id| id == end) {
            if let Some(content) = segment.strip_prefix(&[start, body]) {
                reply.push_str(&self.decode(content)?);
            }
        }
        Ok(reply)
    }
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let add = |word: &str| self.word(word.as_bytes(), &mut out);
        if self.inkling {
            inkling_split(text, add)
        } else {
            split(text, add)
        }
        out
    }
    pub fn chat(&self, text: &str, effort: &str) -> Result<Vec<u32>> {
        ensure!(
            matches!(effort, "off" | "low" | "high" | "xhigh"),
            "invalid reasoning effort"
        );
        let marker = |name: &str| {
            self.special
                .get(name)
                .copied()
                .with_context(|| format!("missing {name}"))
        };
        if self.inkling {
            let level = match effort {
                "low" => "0.2",
                "high" => "0.9",
                "xhigh" => "0.99",
                _ => "0",
            };
            let content = marker("<|content_text|>")?;
            let end = marker("<|end_message|>")?;
            let mut ids = vec![marker("<|message_system|>")?, content];
            ids.extend(self.encode(&format!("Thinking effort level: {level}")));
            ids.extend([end, marker("<|message_user|>")?, content]);
            ids.extend(self.encode(text));
            ids.push(end);
            return Ok(ids);
        }
        let start = marker("<|im_start|>")?;
        let mut out = vec![start];
        for msg in [
            format!("system\nReasoning effort is set to {effort}."),
            format!("user\n{text}"),
        ] {
            out.extend(self.encode(&msg));
            out.push(self.eos);
            out.extend(self.encode("\n"));
            out.push(start);
        }
        out.extend(self.encode("assistant\n"));
        out.push(marker("<think>")?);
        if effort == "off" {
            out.push(marker("</think>")?);
        }
        Ok(out)
    }
    fn word(&self, word: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.ids.get(word) {
            out.push(id);
            return;
        }
        let n = word.len();
        let mut ids: Vec<_> = word.iter().map(|&b| self.bytes[b as usize]).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let pair = |i: usize, j: usize, ids: &[u32]| {
            self.merges
                .get(&(ids[i], ids[j]))
                .map(|&(rank, m)| Reverse((rank, i, j, ids[i], ids[j], m)))
        };
        for i in 1..n {
            if let Some(p) = pair(i - 1, i, &ids) {
                heap.push(p);
            }
        }
        while let Some(Reverse((_, i, j, a, b, m))) = heap.pop() {
            if next[i] != j || ids[i] != a || ids[j] != b {
                continue;
            }
            ids[i] = m;
            ids[j] = u32::MAX;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
                if let Some(p) = pair(i, next[i], &ids) {
                    heap.push(p);
                }
            }
            if let Some(p) = (prev[i] < n).then(|| pair(prev[i], i, &ids)).flatten() {
                heap.push(p);
            }
        }
        out.extend(ids.into_iter().filter(|&id| id != u32::MAX));
    }
}

// Inkling uses the o200k word boundaries and the ranks stored in its GGUF.
// Match the two case-sensitive letter patterns before punctuation. Rust's
// regex engine has no lookahead, so handle the last space of a run here.
fn inkling_split(text: &str, mut emit: impl FnMut(&str)) {
    use std::sync::LazyLock;
    static WORD: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(concat!(
            r"\A(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]|\s+)"
        )).expect("valid o200k split pattern")
    });
    let mut rest = text;
    while !rest.is_empty() {
        let m = WORD
            .find(rest)
            .expect("letter, digit, punctuation or whitespace");
        let mut token = m.as_str();
        if token.len() < rest.len() && !token.ends_with(['\r', '\n']) {
            if let Some((i, last)) = token.char_indices().next_back() {
                if i > 0 && last.is_whitespace() {
                    token = &token[..i];
                }
            }
        }
        emit(token);
        rest = &rest[token.len()..];
    }
}

// Qwen pre-tokenization: single digits, contractions, optional leading punctuation,
// and trailing whitespace/newlines must stay on the right side of BPE boundaries.
fn letter(c: char) -> bool {
    c.is_alphabetic()
        || matches!(c as u32,0x0300..=0x036f|0x1ab0..=0x1aff|0x1dc0..=0x1dff|0x20d0..=0x20ff|0xfe00..=0xfe0f|0xfe20..=0xfe2f)
}
fn split(text: &str, mut emit: impl FnMut(&str)) {
    let mut rest = text;
    while !rest.is_empty() {
        let mut iter = rest.chars();
        let c = iter.next().unwrap();
        let following = iter.next();
        let nl = |c: char| matches!(c, '\n' | '\r');
        let punct = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();
        let mut end = c.len_utf8();
        if c == '\'' {
            if let Some(s) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
                .iter()
                .find(|s| {
                    rest.get(..s.len())
                        .is_some_and(|v| v.eq_ignore_ascii_case(s))
                })
            {
                emit(&rest[..s.len()]);
                rest = &rest[s.len()..];
                continue;
            }
        }
        if letter(c) || (!nl(c) && !c.is_numeric() && following.is_some_and(letter)) {
            for d in rest[end..].chars().take_while(|&x| letter(x)) {
                end += d.len_utf8();
            }
        } else if punct(c) || (c == ' ' && following.is_some_and(punct)) {
            for d in rest[end..].chars().take_while(|&x| punct(x)) {
                end += d.len_utf8();
            }
            for d in rest[end..].chars().take_while(|&x| nl(x)) {
                end += d.len_utf8();
            }
        } else if c.is_whitespace() {
            let mut last_nl = if nl(c) { end } else { 0 };
            let mut before = 0;
            for d in rest[end..].chars().take_while(|x| x.is_whitespace()) {
                before = end;
                end += d.len_utf8();
                if nl(d) {
                    last_nl = end;
                }
            }
            if last_nl != 0 {
                end = last_nl;
            } else if end < rest.len() && before != 0 {
                end = before;
            }
        }
        emit(&rest[..end]);
        rest = &rest[end..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inkling_boundaries() {
        let mut words = Vec::new();
        inkling_split(
            "I'm HELLOworldTest  1234567!\n\n  好e\u{301} .../\n",
            |s| words.push(s.to_owned()),
        );
        assert_eq!(
            words,
            [
                "I'm",
                " HELLOworld",
                "Test",
                " ",
                " ",
                "123",
                "456",
                "7",
                "!\n\n",
                " ",
                " 好e\u{301}",
                " .../\n"
            ]
        );
    }
    #[test]
    fn boundaries() {
        let mut got = vec![];
        split("I'm  中华！12\n\n hello...\n", |w| {
            got.push(w.to_string())
        });
        assert_eq!(
            got,
            ["I", "'m", " ", " 中华", "！", "1", "2", "\n\n", " hello", "...\n"]
        );
        assert_eq!(alphabet().len(), 256);
    }
}

mod codec;
mod prompt;
mod template;
pub use codec::Codec;
pub use prompt::{OpenTurn, PromptStats};
pub use template::Rendered;
