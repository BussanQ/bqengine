//! Row layout of the GGML types used by the text and draft models.
use anyhow::{bail, ensure, Context, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Kind {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Nl = 20,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq2S = 22,
    Iq4Xs = 23,
    NvFp4 = 40,
    Q2_0 = 42,
    BF16 = 30,
}

impl TryFrom<u32> for Kind {
    type Error = anyhow::Error;
    fn try_from(value: u32) -> Result<Self> {
        Ok(match value {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::Iq4Nl,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            40 => Self::NvFp4,
            42 => Self::Q2_0,
            30 => Self::BF16,
            _ => bail!("unsupported GGML type {value}"),
        })
    }
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::NvFp4 => "NVFP4",
            Self::Q2_0 => "Q2_0",
            Self::Iq4Nl => "IQ4_NL",
        }
    }

    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 | Self::Iq4Nl => (32, 18),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::NvFp4 => (64, 36),
            Self::Q2_0 => (64, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    pub fn stride(self, cols: usize) -> Result<usize> {
        let (n, b) = self.block();
        ensure!(
            cols > 0 && cols.is_multiple_of(n),
            "invalid {} width {cols}",
            self.label()
        );
        (cols / n).checked_mul(b).context("row length overflow")
    }
}

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [u8],
    kind: Kind,
    cols: usize,
    stride: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(data: &'a [u8], kind: Kind, cols: usize, rows: usize) -> Result<Self> {
        let stride = kind.stride(cols)?;
        ensure!(
            rows != 0 && stride.checked_mul(rows) == Some(data.len()),
            "wrong matrix length"
        );
        Ok(Self {
            data,
            kind,
            cols,
            stride,
        })
    }
    pub fn kind(self) -> Kind {
        self.kind
    }
    pub fn cols(self) -> usize {
        self.cols
    }
    pub fn rows(self) -> usize {
        self.data.len() / self.stride
    }
    pub fn bytes(self) -> &'a [u8] {
        self.data
    }
    pub fn row(self, index: usize) -> Result<&'a [u8]> {
        ensure!(index < self.rows(), "row {index} out of bounds");
        Ok(&self.data[index * self.stride..(index + 1) * self.stride])
    }
}
