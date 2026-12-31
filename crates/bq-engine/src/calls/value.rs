//! A tagged parameter has no JSON quotes around a string. Use its schema
//! to decide what can be streamed verbatim, and share conversion with the
//! final call so the preview never changes the type of a parameter.
use crate::Tool;
use serde_json::Value;

#[derive(Clone, Copy, Default)]
pub(super) struct Types(u8);
const STRING: u8 = 1;
const INTEGER: u8 = 2;
const NUMBER: u8 = 4;
const BOOL: u8 = 8;
const NULL: u8 = 16;
const ARRAY: u8 = 32;
const OBJECT: u8 = 64;

fn kind(v: &Value) -> u8 {
    match v {
        Value::String(_) => STRING,
        Value::Bool(_) => BOOL,
        Value::Null => NULL,
        Value::Number(n) if n.is_u64() || n.is_i64() => INTEGER,
        Value::Number(_) => NUMBER,
        Value::Array(_) => ARRAY,
        Value::Object(_) => OBJECT,
    }
}
fn named(t: &str) -> u8 {
    match t.trim().to_ascii_lowercase().as_str() {
        "string" | "str" => STRING,
        "integer" | "int" => INTEGER,
        "number" | "float" => NUMBER | INTEGER,
        "boolean" | "bool" => BOOL,
        "null" => NULL,
        "array" | "list" => ARRAY,
        "object" | "dict" => OBJECT,
        _ => 0,
    }
}
fn read(root: &Value, node: &Value, remaining: &mut usize) -> u8 {
    if *remaining == 0 {
        return 0;
    }
    *remaining -= 1;
    let mut types = 0;
    if let Some(target) = node["$ref"]
        .as_str()
        .and_then(|r| r.strip_prefix('#'))
        .and_then(|r| root.pointer(r))
    {
        types = read(root, target, remaining);
    }
    let mut narrow = |other: u8| {
        if other != 0 {
            types = if types == 0 { other } else { types & other };
        }
    };
    if let Some(name) = node["type"].as_str() {
        narrow(named(name));
    }
    if let Some(names) = node["type"].as_array() {
        narrow(
            names
                .iter()
                .filter_map(Value::as_str)
                .fold(0, |a, t| a | named(t)),
        );
    }
    if let Some(list) = node["enum"].as_array() {
        narrow(list.iter().fold(0, |a, v| a | kind(v)));
    }
    if let Some(v) = node.get("const") {
        narrow(kind(v));
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(parts) = node[key].as_array() {
            let mut union = 0;
            for part in parts {
                let subset = read(root, part, remaining);
                if key == "allOf" {
                    narrow(subset);
                } else {
                    union |= subset;
                }
            }
            narrow(union);
        }
    }
    types
}
impl Types {
    pub fn parameter(tool: &Tool, name: &str) -> Self {
        let root = &tool.parameters;
        let prop = root["properties"]
            .get(name)
            .unwrap_or(&root["additionalProperties"]);
        let mut budget = 64;
        Self(read(root, prop, &mut budget))
    }
    pub fn verbatim(self) -> bool {
        self.0 == 0 || self.0 == STRING
    }
    pub fn convert(self, text: &str) -> Value {
        if self.verbatim() {
            return text.into();
        }
        let has_string = self.0 & STRING != 0;
        let Ok(value) = serde_json::from_str::<Value>(text) else {
            return match text.trim() {
                "True" if !has_string && self.0 & BOOL != 0 => true.into(),
                "False" if !has_string && self.0 & BOOL != 0 => false.into(),
                "None" if !has_string && self.0 & NULL != 0 => Value::Null,
                _ => text.into(),
            };
        };
        if has_string && (value.is_string() || self.0 & kind(&value) == 0) {
            return text.into();
        }
        if !has_string && value.is_f64() {
            if let Some(n) = value
                .as_f64()
                .filter(|n| n.fract() == 0. && n.abs() < 9007199254740992.)
            {
                return (n as i64).into();
            }
        }
        value
    }
}
