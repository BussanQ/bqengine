use anyhow::{bail, ensure, Context, Result};

pub(super) struct Reader<'a>(pub(super) &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "unexpected end of GGUF header");
        let (data, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(data)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    pub fn size(&mut self) -> Result<usize> {
        let value = u64::from_le_bytes(self.take(8)?.try_into()?);
        Ok(usize::try_from(value)?)
    }

    pub fn integer(&mut self, ty: u32) -> Result<u64> {
        let n = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 => 4,
            10 | 11 => 8,
            _ => bail!("expected GGUF integer, got type {ty}"),
        };
        let mut bytes = [0u8; 8];
        bytes[..n].copy_from_slice(self.take(n)?);
        ensure!(
            !matches!(ty, 1 | 3 | 5 | 11) || bytes[n - 1] < 128,
            "negative GGUF index"
        );
        Ok(u64::from_le_bytes(bytes))
    }

    pub fn string(&mut self) -> Result<&'a str> {
        let n = self.size()?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }

    // Skip tokenizer data without allocating strings or walking numeric arrays element by element.
    pub fn skip_values(&mut self, ty: u32, count: usize, depth: u8) -> Result<()> {
        let width: usize = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..count {
                    let n = self.size()?;
                    self.take(n)?;
                }
                return Ok(());
            }
            9 => {
                ensure!(depth < 8, "GGUF metadata arrays nested too deeply");
                for _ in 0..count {
                    let element_type = self.u32()?;
                    let n = self.size()?;
                    self.skip_values(element_type, n, depth + 1)?;
                }
                return Ok(());
            }
            _ => bail!("unknown GGUF metadata type {ty}"),
        };
        self.take(
            width
                .checked_mul(count)
                .context("GGUF array size overflow")?,
        )?;
        Ok(())
    }
}
