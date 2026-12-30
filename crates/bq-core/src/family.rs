//! Stable model names shared by file discovery, templating and the runtime.
use anyhow::{bail, Result};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Family {
    Qwen38,
    Qwen36Moe,
    Qwen35Moe,
    FlashNext,
    Qwen4,
    Flint,
    Inkling,
    Muse,
    Nemo,
}

impl Family {
    pub const ALL: [Self; 9] = [
        Self::Qwen38,
        Self::Qwen36Moe,
        Self::Qwen35Moe,
        Self::FlashNext,
        Self::Qwen4,
        Self::Flint,
        Self::Inkling,
        Self::Muse,
        Self::Nemo,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen38 => "Qwen3.8-27B",
            Self::Qwen36Moe => "Qwen3.6-35B-A3B",
            Self::Qwen35Moe => "Qwen3.5-122B-A10B",
            Self::FlashNext => "Qwen3.8-Flash-Next",
            Self::Qwen4 => "Qwen4-35B-A3B",
            Self::Flint => "Flint",
            Self::Inkling => "Inkling-2-Mini",
            Self::Muse => "Muse-Glimmer-1.5-30B",
            Self::Nemo => "NemoChonk-Nano-95B-A7B",
        }
    }
    pub fn named(s: &str) -> Result<Self> {
        for family in Self::ALL {
            if family.name() == s {
                return Ok(family);
            }
        }
        bail!("unrecognized model family {s}")
    }
    pub fn draft(self) -> &'static str {
        match self {
            Self::Qwen38 => "incoai/Qwen3.8-27B-DFlash2",
            Self::Qwen36Moe => "incoai/Qwen3.6-35B-A3B-DFlash2",
            Self::Qwen35Moe => "incoai/Ornith-1.5-122B-DFlash2",
            Self::FlashNext => "incoai/Qwen3.8-Flash-Next-DFlash2",
            Self::Qwen4 => "incoai/Qwen4-35B-A3B-DFlash2",
            Self::Flint => "incoai/Flint-DFlash2",
            Self::Inkling => "incoai/Inkling-2-Mini-DFlash2",
            Self::Muse => "meta-models/Muse-Glimmer-1.5-30B-assistant",
            Self::Nemo => "tlwu/NemoChonk-Nano-95B-A7B-DFlash2",
        }
    }
    pub fn is_qwen(self) -> bool {
        matches!(
            self,
            Self::Qwen38 | Self::Qwen36Moe | Self::Qwen35Moe | Self::FlashNext | Self::Qwen4
        )
    }
    pub fn images(self) -> bool {
        self != Self::Flint
    }
    pub fn video(self) -> bool {
        self == Self::Muse
    }
}
