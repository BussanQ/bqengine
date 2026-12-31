// SPDX-License-Identifier: Apache-2.0
// Aligned direct I/O follows Splash 1.9.3 WeightSource.
use super::{Source, TABLE};
use anyhow::{ensure, Result};
use std::{
    cell::RefCell,
    fs::File,
    os::unix::{fs::FileExt, io::AsRawFd},
};

const BLOCK: usize = 4096;
// A short row can straddle two disk blocks. Each reader owns its
// page-aligned buffer for the duration of this model's I/O pool.
#[repr(align(16384))]
struct Buffer([u8; BLOCK * 2]);
thread_local! {
    static SCRATCH: RefCell<Box<Buffer>> = RefCell::new(Box::new(Buffer([0; BLOCK * 2])));
}

pub(super) struct Reader {
    file: File,
    base: u64,
    size: u64,
    rows: usize,
    stride: usize,
}
impl Reader {
    pub(super) fn open(source: &Source, rows: usize, stride: usize) -> Result<Option<Self>> {
        let Source::Gguf(weights) = source else {
            return Ok(None);
        };
        if !(1..=BLOCK).contains(&stride) {
            return Ok(None);
        }
        let (file, base) = weights.tensor_file(TABLE)?;
        let size = file.metadata()?.len();
        ensure!(
            rows as u64 <= size.saturating_sub(base) / stride as u64,
            "truncated PLE table"
        );
        // SAFETY: the descriptor remains live for the call. This command
        // accepts one integer and changes no file contents.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } != 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            file,
            base,
            size,
            rows,
            stride,
        }))
    }
    pub(super) fn read(&self, row: u32, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == self.stride && (row as usize) < self.rows,
            "invalid PLE row"
        );
        let at = self.base + row as u64 * dst.len() as u64;
        let block = BLOCK as u64;
        let start = at / block * block;
        let end = (at + dst.len() as u64)
            .next_multiple_of(block)
            .min(self.size);
        ensure!(at + dst.len() as u64 <= end, "truncated PLE table");
        SCRATCH.with(|scratch| -> Result<()> {
            let mut scratch = scratch.borrow_mut();
            let bytes = &mut scratch.0[..(end - start) as usize];
            self.file.read_exact_at(bytes, start)?;
            let offset = (at - start) as usize;
            dst.copy_from_slice(&bytes[offset..offset + dst.len()]);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_rows_can_cross_a_block_and_end_at_eof() -> Result<()> {
        let file = tempfile::tempfile()?;
        let sizes = [16, 128, 333, 4096];
        for stride in sizes {
            let base = BLOCK - 5;
            let data = (0..base + 3 * stride)
                .map(|x| (x % 251) as u8)
                .collect::<Vec<_>>();
            file.write_all_at(&data, 0)?;
            let reader = Reader {
                file: file.try_clone()?,
                size: data.len() as u64,
                base: base as u64,
                rows: 3,
                stride,
            };
            let mut dst = vec![0; stride];
            for i in 0..3 {
                reader.read(i, &mut dst)?;
                let at = base + i as usize * stride;
                assert_eq!(&dst, &data[at..at + stride]);
            }
            assert!(reader.read(3, &mut dst).is_err());
            assert!(reader.read(1, &mut dst[1..]).is_err());
        }
        Ok(())
    }
}
