// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, server/constraints.py (tree mask traversal). See THIRD_PARTY_NOTICES.md.
//! Token-level JSON Schema and tool arguments for speculative decoding.
//! The live matcher consumes only confirmed output. Speculative branches
//! use private copies and cannot advance their siblings or the next round.
use anyhow::{bail, ensure, Context, Result};
use bq_core::{Request, ToolCall, ToolChoice};
use bq_tokenizer::Codec;
use llguidance::{api::TopLevelGrammar, Matcher, ParserFactory};
use serde_json::{json, Value};
use std::sync::Arc;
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

pub struct Factory {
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
        Ok(Self {
            parser,
            vocab: env.tok_trie().vocab_size(),
        })
    }
    pub fn start(&self, plan: Plan) -> Result<Constraint> {
        let validator = jsonschema::validator_for(&plan.schema).context("invalid JSON schema")?;
        let parser = self
            .parser
            .create_parser(TopLevelGrammar::from_json_schema(plan.schema))
            .context("schema cannot be used for constrained decoding")?;
        let matcher = Matcher::new(Ok(parser)).into_cancellable();
        if let Some(e) = matcher.get_error() {
            bail!("grammar error: {e}");
        }
        Ok(Constraint {
            matcher,
            validator,
            tools: plan.tools,
            vocab: self.vocab,
        })
    }
}

/// Rebase local references when nesting an argument schema under its tool.
/// Resolvers are intentionally offline. An untrusted schema cannot select a URL.
fn check_references(schema: &mut Value, base: &str, depth: usize) -> Result<()> {
    ensure!(depth <= 96, "JSON schema nesting limit");
    match schema {
        Value::Array(items) => {
            for item in items {
                check_references(item, base, depth + 1)?;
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
                    if !base.is_empty() {
                        *item = format!("#{base}{}", &r[1..]).into();
                    }
                } else if key != "$id" {
                    check_references(item, base, depth + 1)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub struct Plan {
    schema: Value,
    tools: bool,
}
impl Plan {
    pub fn for_request(r: &Request) -> Result<Option<Self>> {
        if !r.constrained() {
            return Ok(None);
        }
        r.validate()?;
        let mut schema = if let Some(schema) = &r.json_schema {
            schema.clone()
        } else {
            let mut choices = Vec::new();
            for tool in &r.tools {
                if matches!(&r.tool_choice,ToolChoice::Named(n) if n!=&tool.name) {
                    continue;
                }
                let mut parameters = tool.parameters.clone();
                parameters["type"] = "object".into();
                check_references(
                    &mut parameters,
                    &format!("/anyOf/{}/properties/arguments", choices.len()),
                    0,
                )?;
                choices.push(json!({"type":"object","properties":{"name":{"const":tool.name},"arguments":parameters},
                    "required":["name","arguments"],"additionalProperties":false}));
            }
            if r.tool_choice == ToolChoice::Auto {
                choices.push(json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}));
            }
            json!({"anyOf":choices})
        };
        ensure!(
            serde_json::to_vec(&schema)?.len() <= 1 << 20,
            "schema exceeds 1 MiB"
        );
        check_references(&mut schema, "", 0)?;
        Ok(Some(Self {
            schema,
            tools: r.uses_tools(),
        }))
    }
    pub fn instruction(&self) -> String {
        let what = if self.tools {
            "Return one JSON object. Use name and arguments to request a tool. Use text only when that option is allowed."
        } else {
            "Return only a JSON value satisfying this schema."
        };
        format!("{what}\n{}", self.schema)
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
    validator: jsonschema::Validator,
    tools: bool,
    vocab: usize,
}

#[derive(Debug, PartialEq)]
pub enum Answer {
    Json,
    Text(String),
    Call(ToolCall),
}

impl Constraint {
    pub fn tools(&self) -> bool {
        self.tools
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

    pub fn finish(&mut self, id: u64, text: &str) -> Result<Answer> {
        ensure!(
            self.matcher.is_accepting()?,
            "incomplete constrained output"
        );
        let value: Value = serde_json::from_str(text).context("expected a complete JSON value")?;
        if let Err(e) = self.validator.validate(&value) {
            bail!("output violates schema at {}", e.instance_path());
        }
        if !self.tools {
            return Ok(Answer::Json);
        }
        if let Some(body) = value.get("text").and_then(Value::as_str) {
            return Ok(Answer::Text(body.into()));
        }
        let name = value["name"]
            .as_str()
            .context("missing tool name")?
            .to_owned();
        let arguments = value["arguments"].clone();
        ensure!(arguments.is_object(), "tool arguments must be an object");
        Ok(Answer::Call(ToolCall {
            id: format!("call_{id:x}"),
            name,
            arguments,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bq_core::Tool;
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
        assert_eq!(c.finish(1, r#""by""#).unwrap(), Answer::Json);
        assert!(c.finish(1, r#""zz""#).is_err());
    }
    #[test]
    fn tool_choice_and_local_refs() {
        let mut r = Request::user("do");
        r.tools.push(Tool{name:"square".into(),description:"".into(),parameters:json!({"type":"object",
            "$defs":{"arg":{"type":"integer"}},"properties":{"n":{"$ref":"#/$defs/arg"}},"required":["n"],"additionalProperties":false})});
        for output in [
            r#"{"name":"square","arguments":{"n":2}}"#,
            r#"{"text":"hello"}"#,
        ] {
            let mut c = parser(&r);
            c.commit(&ids(output)).unwrap();
            let ans = c.finish(42, output).unwrap();
            match ans {
                Answer::Call(t) => assert_eq!(t.arguments["n"], 2),
                Answer::Text(t) => assert_eq!(t, "hello"),
                _ => panic!(),
            }
        }
        r.tool_choice = ToolChoice::Required;
        let mut c = parser(&r);
        let bad = r#"{"text":"hello"}"#;
        assert!(c.commit(&ids(bad)).is_err() || c.finish(1, bad).is_err());
    }
    #[test]
    fn no_remote_references() {
        let mut r = Request::user("x");
        r.json_schema = Some(json!({"$ref":"https://invalid.invalid/schema"}));
        assert!(Plan::for_request(&r).is_err());
    }
}
