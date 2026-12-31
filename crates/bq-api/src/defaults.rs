//! Model defaults apply only to fields omitted from a protocol request.
use crate::Protocol;
use anyhow::{bail, ensure, Context, Result};
use bq_core::{Family, ReasoningEffort, Request, Sampling};
use serde_json::Value;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StrictThinking {
    #[default]
    Off,
    Auto,
    On,
}

#[derive(Debug, Clone)]
pub struct Defaults {
    pub sampling: Sampling,
    pub effort: Option<ReasoningEffort>,
    pub default_effort: Option<ReasoningEffort>,
    pub thinking_budget: Option<u32>,
    pub strict: StrictThinking,
    pub thinking_end_text: Option<String>,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            sampling: Sampling {
                temperature: 1.,
                ..Default::default()
            },
            effort: None,
            default_effort: None,
            thinking_budget: None,
            strict: StrictThinking::Off,
            thinking_end_text: None,
        }
    }
}

pub fn effort(name: &str) -> Result<ReasoningEffort> {
    if name == "off" {
        return Ok(ReasoningEffort::None);
    }
    serde_json::from_value(Value::String(name.into())).context("invalid reasoning effort")
}

fn top_k(v: &Value) -> Result<u32> {
    if v.as_i64() == Some(-1) {
        return Ok(0);
    }
    Ok(v.as_u64()
        .context("top_k must be -1 or a non-negative integer")?
        .min(u32::MAX as u64) as u32)
}

fn number(v: &Value, field: &str) -> Result<f32> {
    let n = v.as_f64().with_context(|| format!("invalid {field}"))?;
    if field == "temperature" {
        ensure!(
            (0.0..=2.0).contains(&n),
            "temperature must be between 0 and 2"
        );
        if n > 0. && n < 0.01 {
            return Ok(0.01);
        }
    }
    Ok(n as f32)
}

const OPTIONS: [&str; 7] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
];

fn set(s: &mut Sampling, key: &str, value: &Value) -> Result<()> {
    match key {
        "temperature" => s.temperature = number(value, key)?,
        "top_p" => s.top_p = number(value, key)?,
        "top_k" => s.top_k = top_k(value)?,
        "min_p" => s.min_p = number(value, key)?,
        "presence_penalty" => s.presence_penalty = number(value, key)?,
        "frequency_penalty" => s.frequency_penalty = number(value, key)?,
        "repetition_penalty" => s.repetition_penalty = number(value, key)?,
        _ => bail!("unsupported sampling default {key}"),
    }
    Ok(())
}

impl Defaults {
    pub fn for_family(family: Family) -> Self {
        Self {
            sampling: Sampling::for_family(family),
            ..Self::default()
        }
    }

    pub fn set_sampling(&mut self, option: &str) -> Result<()> {
        let (key, value) = option.split_once('=').context("expected NAME=VALUE")?;
        let value = if key == "top_k" {
            Value::from(value.parse::<i64>()?)
        } else {
            Value::from(value.parse::<f64>()?)
        };
        let mut sampling = self.sampling.clone();
        set(&mut sampling, key, &value)?;
        sampling.validate()?;
        self.sampling = sampling;
        Ok(())
    }

    pub(crate) fn apply(&self, p: Protocol, v: &Value, r: &mut Request) -> Result<()> {
        r.sampling = self.sampling.clone();
        for key in OPTIONS {
            if let Some(value) = v.get(key) {
                set(&mut r.sampling, key, value)?;
            }
        }
        let seed = &v["seed"];
        r.sampling.seed = if v.get("seed").is_none() || seed.as_i64() == Some(-1) {
            getrandom::u64().map_err(|e| anyhow::anyhow!("random seed unavailable: {e}"))?
        } else {
            seed.as_u64()
                .or_else(|| seed.as_i64().map(|n| n as u64))
                .context("seed must be a 64-bit integer")?
        };
        r.reasoning_effort = self
            .effort
            .or(r.reasoning_effort)
            .or(if p == Protocol::Messages {
                Some(ReasoningEffort::None)
            } else {
                self.default_effort
            });
        r.strict_thinking = match self.strict {
            StrictThinking::On => true,
            StrictThinking::Auto => r.uses_tools(),
            StrictThinking::Off => false,
        };
        // Inkling can open a thinking block itself, even with effort "none".
        // Keep an explicit cap independent of the template's effort switch.
        if r.thinking_budget.is_none() && v["thinking_token_budget"].is_null() {
            r.thinking_budget = self.thinking_budget;
        }
        if r.thinking_budget.is_some() {
            r.thinking_end_text = self.thinking_end_text.clone();
        }
        Ok(())
    }
}
