// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, server/constraints.py (tree mask traversal). See THIRD_PARTY_NOTICES.md.
//! Token-level JSON Schema and tool arguments for speculative decoding.
//! The live matcher consumes only confirmed output. Speculative branches
//! use private copies and cannot advance their siblings or the next round.
use anyhow::{bail, ensure, Context, Result};
mod tools;
use bq_core::{Request, Tool};
use bq_tokenizer::Codec;
use llguidance::{api::TopLevelGrammar, Matcher, ParserFactory};
use serde_json::Value;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, OnceLock},
};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenizerEnv};

struct Env {
    trie: TokTrie,
    codec: Arc<Codec>,
}
impl TokenizerEnv for Env {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }
    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        self.trie
            .tokenize_with_greedy_fallback(bytes, |text| match self.codec.encode(text) {
                Ok(ids)
                    if !ids.iter().any(|&id| self.codec.is_control(id))
                        && self.codec.decode(&ids).as_deref().ok() == Some(text) =>
                {
                    ids
                }
                _ => self.trie.greedy_tokenize(text.as_bytes()),
            })
    }
}

const MAX_GRAMMARS: usize = 32;
const MAX_SOURCE_BYTES: usize = 8 << 20;

// A miss owns one slot. Same-key callers wait on that slot only. Neither
// parser compilation nor deep cloning holds the vocabulary-wide lock.
type Slot = Arc<OnceLock<Result<Mutex<Constraint>, String>>>;
#[derive(Default)]
struct GrammarCache {
    entries: VecDeque<(Vec<u8>, Slot)>,
    pending: HashMap<Vec<u8>, Slot>,
    bytes: usize,
}

impl GrammarCache {
    fn get(&mut self, key: &[u8]) -> Option<Slot> {
        let at = self.entries.iter().position(|(source, _)| source == key)?;
        let entry = self.entries.remove(at)?;
        let constraint = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Some(constraint)
    }

    fn insert(&mut self, key: Vec<u8>, constraint: &Slot) {
        if key.len() > MAX_SOURCE_BYTES {
            return;
        }
        while self.entries.len() >= MAX_GRAMMARS || self.bytes + key.len() > MAX_SOURCE_BYTES {
            let (old, _) = self.entries.pop_front().unwrap();
            self.bytes -= old.len();
        }
        self.bytes += key.len();
        self.entries.push_back((key, Arc::clone(constraint)));
    }
}

pub struct Factory {
    // Per vocabulary. Only pristine matchers enter the LRU.
    cache: Mutex<GrammarCache>,
    parser: ParserFactory,
    vocab: usize,
}
impl Factory {
    pub fn new(codec: Arc<Codec>, vocab: u32) -> Result<Self> {
        ensure!(
            vocab > 0 && vocab <= 1_000_000 && codec.eos() < vocab,
            "invalid constraint vocabulary"
        );
        let mut words = Vec::with_capacity(vocab as usize);
        let mut stops = vec![codec.eos()];
        let mut bytes = 0;
        for id in 0..vocab {
            if codec.is_stop(id) && !stops.contains(&id) {
                stops.push(id);
            }
            let mut word = Vec::new();
            if let Ok(piece) = codec.piece(id) {
                ensure!(piece.len() <= 4096, "token too long for grammar");
                if codec.is_control(id) {
                    word.push(TokTrie::SPECIAL_TOKEN_MARKER);
                }
                word.extend_from_slice(piece);
            }
            bytes += word.len();
            ensure!(bytes <= 256 << 20, "tokenizer too large for grammar");
            words.push(word);
        }
        let trie =
            TokTrie::from(&TokRxInfo::new(vocab, codec.eos()), &words).with_eos_tokens(&stops);
        Self::from_env(Arc::new(Env { trie, codec }))
    }
    fn from_env(env: TokEnv) -> Result<Self> {
        let mut parser = ParserFactory::new_simple(&env)?;
        parser.set_stderr_log_level(0);
        parser.limits_mut().step_max_items = 150_000;
        Ok(Self {
            cache: Mutex::default(),
            parser,
            vocab: env.tok_trie().vocab_size(),
        })
    }
    pub fn start(&self, plan: Plan) -> Result<Constraint> {
        self.compile(
            serde_json::to_vec(&("json", &plan.schema))?,
            TopLevelGrammar::from_json_schema(plan.schema.clone()),
            Some(&plan.schema),
        )
    }

    pub fn start_tools(&self, r: &Request, codec: &Codec, thinking: bool) -> Result<Constraint> {
        let grammar = tools::grammar(r, codec, thinking)?;
        let source = serde_json::to_vec(&("lark", &grammar, &r.json_schema))?;
        self.compile(
            source,
            TopLevelGrammar::from_lark(grammar),
            r.json_schema.as_ref(),
        )
    }

    fn compile(
        &self,
        source: Vec<u8>,
        grammar: TopLevelGrammar,
        schema: Option<&Value>,
    ) -> Result<Constraint> {
        let (slot, miss) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = cache.get(&source) {
                (slot, false)
            } else if let Some(slot) = cache.pending.get(&source) {
                (slot.clone(), false)
            } else {
                let slot = Slot::default();
                cache.pending.insert(source.clone(), slot.clone());
                (slot, true)
            }
        };
        let result = slot.get_or_init(|| {
            self.build(grammar, schema)
                .map(Mutex::new)
                .map_err(|e| format!("{e:#}"))
        });
        if miss {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.pending.remove(&source);
            if result.is_ok() {
                cache.insert(source, &slot);
            }
        }
        let pristine = result.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
        let fresh = pristine.lock().unwrap_or_else(|e| e.into_inner()).fresh();
        Ok(fresh)
    }

    fn build(&self, grammar: TopLevelGrammar, schema: Option<&Value>) -> Result<Constraint> {
        let validator = schema
            .map(jsonschema::validator_for)
            .transpose()
            .context("invalid JSON schema")?;
        let parser = self
            .parser
            .create_parser(grammar)
            .context("cannot compile output grammar")?;
        let matcher = Matcher::new(Ok(parser)).into_cancellable();
        if let Some(e) = matcher.get_error() {
            bail!("grammar error: {e}");
        }
        let fresh = Constraint {
            matcher,
            validator: validator.map(Arc::new),
            vocab: self.vocab,
        };
        Ok(fresh)
    }
}

// Schemas supplied by a caller may reference their own document only.
fn check_references(schema: &Value, depth: usize) -> Result<()> {
    ensure!(depth <= 96, "JSON schema nesting limit");
    match schema {
        Value::Array(items) => {
            for item in items {
                check_references(item, depth + 1)?;
            }
        }
        Value::Object(o) => {
            for (key, item) in o {
                if matches!(key.as_str(), "$ref" | "$dynamicRef" | "$recursiveRef") {
                    let r = item.as_str().context("expected a reference string")?;
                    ensure!(
                        r == "#" || r.starts_with("#/"),
                        "only local JSON pointer references are supported"
                    );
                } else {
                    check_references(item, depth + 1)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn validate_arguments(tool: &Tool, arguments: &Value) -> Result<()> {
    ensure!(arguments.is_object(), "expected an argument object");
    if tool.strict {
        check_references(&tool.parameters, 0)?;
        let validator = jsonschema::validator_for(&tool.parameters)?;
        if let Err(e) = validator.validate(arguments) {
            bail!(
                "invalid arguments for {} at {}",
                tool.name,
                e.instance_path()
            );
        }
    }
    Ok(())
}

/// A schema is a decoder constraint, never a synthetic message.
pub struct Plan {
    schema: Value,
}
impl Plan {
    pub fn for_request(r: &Request) -> Result<Option<Self>> {
        let mut size = 0;
        for tool in &r.tools {
            size += serde_json::to_vec(&tool.parameters)?.len();
            check_references(&tool.parameters, 0)?;
            if tool.strict {
                jsonschema::validator_for(&tool.parameters)
                    .context("invalid strict tool schema")?;
            }
        }
        if let Some(schema) = &r.json_schema {
            size += serde_json::to_vec(schema)?.len();
            check_references(schema, 0)?;
        }
        ensure!(size <= 1 << 20, "schema exceeds 1 MiB");
        Ok(r.json_schema.clone().map(|schema| Self { schema }))
    }
}

/// Validate schema syntax and its grammar without creating a model tokenizer.
/// The actual request will use the model's vocabulary, including all stop IDs.
pub fn validate_request(request: &Request) -> Result<()> {
    request.validate()?;
    if let Some(plan) = Plan::for_request(request)? {
        let factory = Factory::from_env(Arc::new(toktrie::ApproximateTokEnv::single_byte()))?;
        let mut constraint = factory.start(plan)?;
        constraint.masks(&[], &[])?;
    }
    Ok(())
}

pub struct Masks {
    pub words: Vec<u32>,
    pub forced: Vec<u32>,
}
pub struct Constraint {
    matcher: Matcher,
    validator: Option<Arc<jsonschema::Validator>>,
    vocab: usize,
}

impl Constraint {
    fn fresh(&self) -> Self {
        Self {
            matcher: self.matcher.deep_clone(),
            validator: self.validator.clone(),
            vocab: self.vocab,
        }
    }
    pub fn needs_json(&self) -> bool {
        self.validator.is_some()
    }
    pub fn commit(&mut self, ids: &[u32]) -> Result<()> {
        for &id in ids {
            ensure!(
                (id as usize) < self.vocab,
                "constraint token outside vocabulary"
            );
            if self.matcher.is_stopped()
                && self.matcher.is_accepting()?
                && self
                    .matcher
                    .tok_env()?
                    .tok_trie()
                    .eos_tokens()
                    .contains(&id)
            {
                continue;
            }
            self.matcher
                .consume_token(id)
                .context("token violates grammar")?;
        }
        Ok(())
    }

    pub fn masks(&mut self, tokens: &[u32], parents: &[u32]) -> Result<Masks> {
        ensure!(
            tokens.len() == parents.len() && tokens.len() <= 64,
            "invalid verify tree dimensions"
        );
        let stride = self.vocab.div_ceil(32);
        let mut words = vec![0u32; stride * (tokens.len() + 1)];
        let mut forced = vec![];
        let mut states: Vec<Option<Matcher>> = Vec::with_capacity(tokens.len() + 1);
        let stops = self.matcher.tok_env()?.tok_trie().eos_tokens().to_vec();
        for row in 0..=tokens.len() {
            let mut branch = if row == 0 {
                Some(self.matcher.deep_clone())
            } else {
                let token = tokens[row - 1];
                let parent = match parents[row - 1] {
                    u32::MAX => 0,
                    p => p as usize + 1,
                };
                ensure!(parent < row, "verify parent must precede its child");
                let allowed = (token as usize) < self.vocab
                    && !stops.contains(&token)
                    && words[parent * stride + token as usize / 32] & (1 << (token % 32)) != 0;
                if allowed {
                    if let Some(m) = &states[parent] {
                        let mut next = m.deep_clone();
                        if next.try_consume_tokens(&[token])? == 1 {
                            Some(next)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(m) = &mut branch {
                let mask = m.compute_mask_or_eos()?;
                let raw = mask.as_slice();
                ensure!(
                    raw.len() >= stride && raw[..stride].iter().any(|&x| x != 0),
                    "empty grammar mask"
                );
                words[row * stride..(row + 1) * stride].copy_from_slice(&raw[..stride]);
                if !m.is_stopped() && (row != 0 || tokens.is_empty()) {
                    for id in m.compute_ff_tokens().into_iter().take(7) {
                        ensure!(
                            (id as usize) < self.vocab,
                            "forced token outside vocabulary"
                        );
                        forced.extend([row as u32, id]);
                    }
                }
            } else {
                // A rejected branch can never be selected, but its GPU row
                // still needs a non-empty distribution.
                let parent = match parents[row - 1] {
                    u32::MAX => 0,
                    p => p as usize + 1,
                };
                words.copy_within(parent * stride..(parent + 1) * stride, row * stride);
            }
            states.push(branch);
        }
        Ok(Masks { words, forced })
    }

    pub fn finish(&mut self, text: &str, called: bool) -> Result<()> {
        ensure!(
            self.matcher.is_accepting()?,
            "incomplete constrained output"
        );
        if let Some(validator) = self.validator.as_ref().filter(|_| !called) {
            let value: Value =
                serde_json::from_str(text).context("expected a complete JSON value")?;
            if let Err(e) = validator.validate(&value) {
                bail!("output violates schema at {}", e.instance_path());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn parser(r: &Request) -> Constraint {
        Factory::from_env(Arc::new(toktrie::ApproximateTokEnv::single_byte()))
            .unwrap()
            .start(Plan::for_request(r).unwrap().unwrap())
            .unwrap()
    }
    fn ids(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }
    #[test]
    fn grammar_lru_reuses_pristine_matchers_and_bounds_source() {
        let f = Factory::from_env(Arc::new(toktrie::ApproximateTokEnv::single_byte())).unwrap();
        let plan = || Plan {
            schema: json!({"enum":["one","two"]}),
        };
        let mut a = f.start(plan()).unwrap();
        a.commit(&ids(r#""one""#)).unwrap();
        let mut b = f.start(plan()).unwrap();
        b.commit(&ids(r#""two""#)).unwrap();
        assert!(Arc::ptr_eq(
            a.validator.as_ref().unwrap(),
            b.validator.as_ref().unwrap()
        ));
        let mut cache = f.cache.lock().unwrap();
        assert_eq!(cache.entries.len(), 1);
        let source = cache.entries[0].0.clone();
        let pristine = cache.entries[0].1.clone();
        for i in 0..MAX_GRAMMARS - 1 {
            cache.insert(vec![i as u8], &pristine);
        }
        assert!(cache.get(&source).is_some());
        cache.insert(vec![255], &pristine);
        assert!(cache.get(&[0]).is_none() && cache.get(&source).is_some());
        cache.insert(vec![1; MAX_SOURCE_BYTES + 1], &pristine);
        assert_eq!(cache.entries.len(), MAX_GRAMMARS);
        cache.insert(vec![2; MAX_SOURCE_BYTES], &pristine);
        assert_eq!((cache.entries.len(), cache.bytes), (1, MAX_SOURCE_BYTES));
    }
    #[test]
    fn concurrent_cache_misses_share_only_the_pristine_matcher() {
        let f = Factory::from_env(Arc::new(toktrie::ApproximateTokEnv::single_byte())).unwrap();
        let ready = std::sync::Barrier::new(8);
        let slots = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..8)
                .map(|n| {
                    let f = &f;
                    let ready = &ready;
                    s.spawn(move || {
                        ready.wait();
                        let mut c = f
                            .start(Plan {
                                schema: json!({"type":"string","minLength":n%2+1}),
                            })
                            .unwrap();
                        c.commit(&ids(r#""hi""#)).unwrap();
                        c.finish(r#""hi""#, false).unwrap();
                        c.validator.unwrap()
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (n, slot) in slots.iter().enumerate() {
            assert!(Arc::ptr_eq(slot, &slots[n % 2]));
        }
        let cache = f.cache.lock().unwrap();
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.pending.is_empty());
    }

    #[test]
    fn rejected_branch_and_sibling_do_not_advance_matcher() {
        let mut r = Request::user("choose");
        r.json_schema = Some(json!({"type":"string","enum":["ax","by"]}));
        let mut c = parser(&r);
        c.commit(&ids("\"")).unwrap();
        let words = c
            .masks(&ids("axb?"), &[u32::MAX, 0, u32::MAX, 2])
            .unwrap()
            .words;
        let stride = words.len() / 5;
        let allows = |r: usize, b: u8| words[r * stride + (b as usize) / 32] & (1 << (b % 32)) != 0;
        assert!(
            allows(0, b'a')
                && allows(0, b'b')
                && allows(1, b'x')
                && !allows(1, b'y')
                && allows(3, b'y')
        );
        assert_eq!(words[3 * stride..4 * stride], words[4 * stride..]);
        assert!(c.masks(&[1], &[0]).is_err());
        c.commit(&ids("by\"")).unwrap();
        c.finish(r#""by""#, false).unwrap();
        assert!(c.finish(r#""zz""#, false).is_err());
    }
    #[test]
    fn tool_choice_and_local_refs() {
        let mut r = Request::user("do");
        r.tools.push(Tool{name:"square".into(),description:"".into(),strict:false,parameters:json!({"type":"object",
            "$defs":{"arg":{"type":"integer"}},"properties":{"n":{"$ref":"#/$defs/arg"}},"required":["n"],"additionalProperties":false})});
        assert!(!r.constrained());
        assert!(Plan::for_request(&r).unwrap().is_none());
        r.tools[0].strict = true;
        assert!(r.constrained());
        assert!(Plan::for_request(&r).unwrap().is_none());
        validate_arguments(&r.tools[0], &json!({"n":2})).unwrap();
        assert!(validate_arguments(&r.tools[0], &json!({"n":"2"})).is_err());
    }
    #[test]
    fn no_remote_references() {
        let mut r = Request::user("x");
        r.json_schema = Some(json!({"$ref":"https://invalid.invalid/schema"}));
        assert!(Plan::for_request(&r).is_err());
    }
}
