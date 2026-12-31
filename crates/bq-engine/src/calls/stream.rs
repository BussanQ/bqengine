//! Incremental previews consume only verified bytes. Retain a possible tag
//! suffix, a partial UTF-8 code point and the final object close. The latter
//! is released only after the complete frame and strict schema pass validation.
use super::{resolve, tags, Calls, Types};
use crate::{Event, Family, Tool, ToolChoice};
use anyhow::{ensure, Result};
#[cfg(test)]
use serde_json::Value;

#[derive(Default)]
pub(super) struct Preview {
    tool: Option<usize>,
    cursor: usize,
    json: Json,
    fields: std::collections::HashSet<String>,
    value: Option<Field>,
    disabled: bool,
}

struct Field {
    types: Types,
    keep: bool,
    start: usize,
}

#[derive(Default)]
struct Json {
    depth: usize,
    quoted: bool,
    escape: bool,
    closed: bool,
}

fn valid_prefix(bytes: &[u8]) -> Result<&str> {
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(e) if e.error_len().is_none() => Ok(std::str::from_utf8(&bytes[..e.valid_up_to()])?),
        Err(e) => Err(e.into()),
    }
}

// Locate a native header without guessing a tool from ordinary answer text.
// Unusual but valid envelopes can still use the complete-frame decoder.
fn header<'a>(family: Family, head: &'a str, raw: &'a str) -> Option<(&'a str, &'a str)> {
    let raw = raw.trim_start();
    match family {
        Family::Inkling => {
            let mut s = raw.strip_prefix('{')?.trim_start();
            if let Some(after) = s.strip_prefix("\"name\"") {
                let after = after.trim_start().strip_prefix(':')?.trim_start();
                let mut reader = serde_json::Deserializer::from_str(after).into_iter::<String>();
                let parsed = reader.next()?.ok()?;
                if !head.is_empty() && !parsed.eq_ignore_ascii_case(head) {
                    return None;
                }
                s = after[reader.byte_offset()..]
                    .trim_start()
                    .strip_prefix(',')?
                    .trim_start();
            }
            Some((
                head,
                s.strip_prefix("\"args\"")?
                    .trim_start()
                    .strip_prefix(':')?
                    .trim_start(),
            ))
        }
        Family::Nemo => raw.split_once("[ARGS]"),
        Family::Flint => Some(raw.split_at(raw.find("<arg_key>")?)),
        Family::Muse => {
            let (name, rest) = raw
                .strip_prefix("<atem:function_calls>")?
                .trim_start()
                .strip_prefix("<atem:invoke name=\"")?
                .split_once("\">")?;
            head.rsplit_once("to=")
                .is_some_and(|(_, n)| n == name)
                .then_some((name, rest))
        }
        _ => raw.strip_prefix("<function=")?.split_once('>'),
    }
}

impl Calls {
    pub fn push(
        &mut self,
        id: u64,
        family: Family,
        head: &[u8],
        bytes: &[u8],
        out: &mut Vec<Event>,
    ) -> Result<()> {
        ensure!(
            self.bytes.len() + bytes.len() <= 16 << 20,
            "tool call exceeds 16 MiB"
        );
        self.bytes.extend_from_slice(bytes);
        let preview = &mut self.preview;
        if preview.disabled {
            return Ok(());
        }
        let json = matches!(family, Family::Nemo | Family::Inkling);
        let mut delta = String::new();
        if preview.tool.is_none() {
            // Bound repeated header scans even for malformed output.
            if self.bytes.len() > 8192 {
                preview.disabled = true;
                return Ok(());
            }
            let raw = valid_prefix(&self.bytes)?;
            let Some((name, rest)) = header(family, std::str::from_utf8(head)?.trim(), raw) else {
                return Ok(());
            };
            let rest = rest.trim_start();
            if json && !rest.starts_with('{') {
                return Ok(());
            }
            let name = name.trim();
            let Some(index) = resolve(&self.tools, name) else {
                return Ok(());
            };
            let name = self.tools[index].name.as_str();
            if self.choice == ToolChoice::None
                || matches!(&self.choice,ToolChoice::Named(n) if n!=name)
                || self.count != 0
                    && (!self.parallel || matches!(self.choice, ToolChoice::Named(_)))
            {
                preview.disabled = true;
                return Ok(());
            }
            preview.cursor = raw.len() - rest.len();
            preview.tool = Some(index);
            out.push(Event::ToolStart {
                id: format!("call_{id}_{}", self.count),
                name: name.into(),
            });
            if !json {
                delta.push('{');
            }
        }
        if json {
            let part = valid_prefix(&self.bytes[preview.cursor..])?;
            let end = preview.json.scan(part);
            delta.push_str(&part[..end]);
            preview.cursor += part.len();
        } else {
            preview.tagged(
                family,
                &self.tools[preview.tool.unwrap()],
                &self.bytes,
                &mut delta,
            )?;
        }
        if !delta.is_empty() {
            out.push(Event::ToolArguments { delta });
        }
        Ok(())
    }

    pub fn end(
        &mut self,
        id: u64,
        family: Family,
        head: &[u8],
        out: &mut Vec<Event>,
    ) -> Result<()> {
        let preview = std::mem::take(&mut self.preview);
        let call = self.complete(id, family, head)?;
        if preview.tool.is_some() {
            ensure!(
                if matches!(family, Family::Nemo | Family::Inkling) {
                    preview.json.closed
                } else {
                    preview.value.is_none()
                        && call
                            .arguments
                            .as_object()
                            .is_some_and(|a| a.len() == preview.fields.len())
                },
                "incomplete argument preview"
            );
            out.push(Event::ToolArguments { delta: "}".into() });
        }
        out.push(Event::ToolCall { call });
        Ok(())
    }
}

impl Json {
    fn scan(&mut self, s: &str) -> usize {
        if self.closed {
            return 0;
        }
        for (i, c) in s.bytes().enumerate() {
            if self.escape {
                self.escape = false;
            } else if !self.quoted && c == b'{' {
                self.depth += 1;
            } else if !self.quoted && c == b'}' {
                self.depth -= 1;
                if self.depth == 0 {
                    self.closed = true;
                    return i;
                }
            } else if c == b'"' {
                self.quoted = !self.quoted;
            } else if self.quoted && c == b'\\' {
                self.escape = true;
            }
        }
        s.len()
    }
}

impl Preview {
    fn tagged(
        &mut self,
        family: Family,
        tool: &Tool,
        bytes: &[u8],
        out: &mut String,
    ) -> Result<()> {
        let (open, mid, close) = tags(family);
        loop {
            let rest = valid_prefix(&bytes[self.cursor..])?;
            if self.value.is_none() {
                let Some((name, tail)) = rest
                    .trim_start()
                    .strip_prefix(open)
                    .and_then(|s| s.split_once(mid))
                else {
                    break;
                };
                // Wait for a byte to distinguish formatting LF from data.
                if tail.is_empty() {
                    break;
                }
                self.cursor += rest.len() - tail.strip_prefix('\n').unwrap_or(tail).len();
                let name = name.trim();
                let keep = !name.is_empty() && self.fields.insert(name.to_owned());
                let types = Types::parameter(tool, name);
                if keep {
                    if self.fields.len() > 1 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(name)?);
                    out.push(':');
                    if types.verbatim() {
                        out.push('"');
                    }
                }
                self.value = Some(Field {
                    start: self.cursor,
                    types,
                    keep,
                });
                continue;
            }
            let field = self.value.as_ref().unwrap();
            let end = rest.find(close);
            // Withhold a possible delimiter and the single formatting LF
            // immediately before it. Scan long values only once.
            let n = end.unwrap_or_else(|| {
                let keep = (1..=rest.len().min(close.len() - 1))
                    .rev()
                    .find(|&n| rest.ends_with(&close[..n]))
                    .unwrap_or(0);
                rest.len() - keep
            });
            let part = &rest[..n];
            let part = part.strip_suffix('\n').unwrap_or(part);
            if field.keep && field.types.verbatim() && !part.is_empty() {
                let escaped = serde_json::to_string(part)?;
                out.push_str(&escaped[1..escaped.len() - 1]);
            }
            let Some(end) = end else {
                self.cursor += part.len();
                break;
            };
            if field.keep && field.types.verbatim() {
                out.push('"');
            } else if field.keep {
                let value = std::str::from_utf8(&bytes[field.start..self.cursor + end])?;
                let value = value.strip_suffix('\n').unwrap_or(value);
                out.push_str(&field.types.convert(value).to_string());
            }
            self.cursor += end + close.len();
            self.value = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Request;
    use serde_json::json;

    #[test]
    fn one_byte_chunks_preserve_strings_unicode_and_nested_arguments() -> Result<()> {
        let mut r = Request::user("hi");
        r.tools.push(Tool{name:"write".into(),strict:true,description:String::new(),
            parameters:json!({"type":"object","properties":{"text":{"type":"string"},"extra":{"type":"object"}},"required":["text","extra"]})});
        let value = "中文\n\"x\"}\\\n</paramete!>\n";
        let args = json!({"text":value,"extra":{"n":[3,{},true]}});
        for (family,head,raw) in [
            (Family::Qwen4,"", format!("<function=write>\n<parameter=text>\n{value}\n</parameter>\n<parameter=extra>\n{}\n</parameter>\n</function>",args["extra"])),
            (Family::Inkling,"write",format!(" {{ \"name\" : \"write\", \"args\": {args} }}")),
            (Family::Nemo,"",format!("write[ARGS]{args}"))
        ]{
            let mut calls=Calls::new(&r);
            let mut events=vec![];
            for byte in raw.as_bytes().chunks(1){
                calls.push(7,family,head.as_bytes(),byte,&mut events)?;
            }
            let payload=|events:&[Event]|events.iter().filter_map(|e|match e{Event::ToolArguments{delta}=>Some(delta.as_str()),_=>None}).collect::<String>();
            assert!(matches!(events.first(),Some(Event::ToolStart{name,..}) if name=="write"));
            let unfinished=payload(&events);
            assert!(unfinished.contains("中文"));
            assert!(serde_json::from_str::<Value>(&unfinished).is_err());
            assert!(events.iter().all(|e|!matches!(e,Event::ToolCall{..})));
            calls.end(7,family,head.as_bytes(),&mut events)?;
            assert_eq!(serde_json::from_str::<Value>(&payload(&events))?,args);
            assert!(matches!(events.last(),Some(Event::ToolCall{call}) if call.arguments==args));
        }
        Ok(())
    }

    #[test]
    fn failed_validation_withholds_object_close() -> Result<()> {
        let mut r = Request::user("hi");
        r.tools.push(Tool {
            name: "a".into(),
            strict: true,
            description: String::new(),
            parameters: json!({"type":"object","required":["valid"]}),
        });
        let mut calls = Calls::new(&r);
        let mut events = vec![];
        calls.push(
            1,
            Family::Inkling,
            b"a",
            br#"{"name":"a","args":{"invalid":true}}"#,
            &mut events,
        )?;
        assert!(calls.end(1, Family::Inkling, b"a", &mut events).is_err());
        assert!(!events.iter().any(|e| matches!(e, Event::ToolCall { .. })));
        assert!(
            matches!(events.last(),Some(Event::ToolArguments{delta}) if delta.ends_with("true"))
        );
        Ok(())
    }
}

#[cfg(test)]
mod conversion_tests {
    use super::*;
    use crate::Request;
    use serde_json::json;

    fn tool(name: &str) -> Tool {
        Tool {
            name: name.into(),
            description: String::new(),
            strict: false,
            parameters: json!({
                "type":"object","$defs":{"flag":{"type":"boolean"}},"properties":{
                    "n":{"type":"integer"},"label":{"type":"string"},
                    "maybe":{"type":["integer","string"]},"ok":{"$ref":"#/$defs/flag"},
                    "choice":{"enum":[true,2,"off"]},"extra":{"anyOf":[{"type":"object"},{"type":"null"}]}
                }
            }),
        }
    }

    #[test]
    fn tool_argument_conversion_is_identical_in_preview_and_result() -> Result<()> {
        let mut r = Request::user("hi");
        r.tools = vec![tool("lookup")];
        let mut calls = Calls::new(&r);
        let mut raw = String::from("<function=LOOKUP>\n");
        for (key, value) in [
            ("n", "2.0"),
            ("n", "8"),
            ("label", "007"),
            ("maybe", "12"),
            ("ok", "True"),
            ("choice", "2"),
            ("extra", "None"),
            ("undeclared", "42"),
        ] {
            raw.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
        raw.push_str("</function>");
        let mut events = vec![];
        for part in raw.as_bytes().chunks(2) {
            calls.push(3, Family::Qwen4, b"", part, &mut events)?;
        }
        calls.end(3, Family::Qwen4, b"", &mut events)?;
        let expected = json!({"n":2,"label":"007","maybe":12,"ok":true,"choice":2,"extra":null,"undeclared":"42"});
        let stream = events
            .iter()
            .filter_map(|e| match e {
                Event::ToolArguments { delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(serde_json::from_str::<Value>(&stream)?, expected);
        assert!(matches!(events.first(),Some(Event::ToolStart{name,..}) if name=="lookup"));
        assert!(
            matches!(events.last(),Some(Event::ToolCall{call}) if call.name=="lookup" && call.arguments==expected)
        );
        Ok(())
    }

    #[test]
    fn tool_names_need_a_unique_match_and_agree_with_the_envelope() -> Result<()> {
        let mut r = Request::user("hi");
        r.tools = vec![tool("lookup"), tool("Other")];
        let raw = br#"{"name":"LOOKUP","args":{"n":7}}"#;
        let parse = |r: &Request, head: &[u8]| -> Result<Vec<Event>> {
            let mut calls = Calls::new(r);
            let mut events = vec![];
            calls.push(4, Family::Inkling, head, raw, &mut events)?;
            calls.end(4, Family::Inkling, head, &mut events)?;
            Ok(events)
        };
        assert!(matches!(parse(&r,b"")?.last(),Some(Event::ToolCall{call}) if call.name=="lookup"));
        assert!(parse(&r, b"other").is_err());
        assert!(parse(&r, b"unknown").is_err());
        r.tools.push(tool("Lookup"));
        assert!(parse(&r, b"LOOKUP").is_err());
        Ok(())
    }
}
