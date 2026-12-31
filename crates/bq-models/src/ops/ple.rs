// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 model/Qwen4Steps and NgramEmbedding.
//! The PLE table is much larger than the active n-grams. Keep it mapped,
//! cache packed rows, and stage only the rows needed by this command.
mod reader;
use super::Work;
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, CHUNK, VERIFY},
    weights::{Encoding, Layer, Source, FORMATS},
};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::collections::HashMap;

const HEADS: usize = 16;
const HISTORY: usize = 9;
const TABLE: &str = "per_layer_token_embd.weight";

struct Hash {
    eos: u32,
    multiply: [u64; 3],
    offsets: [u64; HEADS],
    sizes: [u64; HEADS],
}
impl Hash {
    fn new(src: &Source, s: Layout, rows: usize) -> Result<Self> {
        #[cfg(test)]
        if matches!(src, Source::Shapes(_)) {
            return Ok(Self {
                eos: 248044,
                multiply: [1; 3],
                offsets: [0; HEADS],
                sizes: [1; HEADS],
            });
        }
        let (eos, offsets, sizes, multiply) = match src {
            Source::Gguf(w) => {
                let header = w.header();
                (
                    u32::try_from(header.integer("qwen4exp.ple.eos_token_id")?)?,
                    header.integers("qwen4exp.ple.head_offsets")?,
                    header.integers("qwen4exp.ple.head_vocab_sizes")?,
                    header.integers("qwen4exp.ple.layer_multipliers")?,
                )
            }
            Source::Safe(ckpt) => {
                let h = ckpt
                    .ple
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing n-gram metadata"))?;
                (
                    248044,
                    h.offsets.clone(),
                    h.sizes.clone(),
                    h.multiply.clone(),
                )
            }
            #[cfg(test)]
            Source::Shapes(_) => unreachable!(),
        };
        ensure!(
            eos == 248044
                && offsets.len() >= HEADS
                && sizes.len() >= HEADS
                && multiply.len() >= 3
                && multiply[..3]
                    .iter()
                    .all(|&m| m <= i64::MAX as u64 / s.vocab as u64),
            "invalid PLE hash metadata"
        );
        for i in 0..HEADS {
            ensure!(
                sizes[i] > 0 && sizes[i] <= rows as u64 && offsets[i] <= rows as u64 - sizes[i],
                "invalid PLE head range"
            );
        }
        Ok(Self {
            eos,
            multiply: multiply[..3].try_into()?,
            offsets: offsets[..HEADS].try_into()?,
            sizes: sizes[..HEADS].try_into()?,
        })
    }
    fn append(&self, token: u32, prior: [u32; 2], out: &mut Vec<u32>) -> [u32; 2] {
        let mut hash = token as u64 * self.multiply[0];
        for (j, x) in prior.into_iter().enumerate() {
            hash ^= x as u64 * self.multiply[j + 1];
            for k in j * 8..j * 8 + 8 {
                out.push((self.offsets[k] + hash % self.sizes[k]) as u32);
            }
        }
        if token == self.eos {
            [token; 2]
        } else {
            [token, prior[0]]
        }
    }

    /// Follow each verification row's parent chain. Padded rows are
    /// assigned the first anchor, just as in the file-backed gather.
    fn tree(
        &self,
        p: &mut Compute<'_>,
        lanes: usize,
        rows: usize,
        buffers: [&Buf; 5],
    ) -> Result<()> {
        p.call(
            "ngram_embedding_hash",
            rows.div_ceil(256),
            256,
            &buffers,
            &NgramHashParams {
                lanes: lanes as u32,
                rows: rows as u32,
                ngram: 3,
                heads_per_ngram: 8,
                eos: self.eos,
                multipliers: self.multiply,
                vocabularies: self.sizes.map(|n| n as u32),
                offsets: self.offsets.map(|n| n as u32),
                padding: 0,
            },
        )
    }
}

pub(crate) struct Ple {
    src: std::rc::Rc<Source>,
    hash: Hash,
    stride: usize,
    pub resident: bool,
    before: Buf,
    format: u32,
    kernel: String,
    h: usize,
    cache: Buf,
    keys: Vec<u32>,
    slots: HashMap<u32, usize>,
    next: usize,
    staging: Buf,
    indices: Buf,
    rows: Buf,
    key: Buf,
    value: Buf,
    gated: Buf,
    input: Buf,
    readers: Option<rayon::ThreadPool>,
    file: Option<reader::Reader>,
    pub hits: u64,
    pub reads: u64,
}

impl Ple {
    pub(super) fn new(
        gpu: &Gpu,
        s: Layout,
        src: std::rc::Rc<Source>,
        capacity: u64,
        mut scratch: super::Scratch<'_>,
    ) -> Result<Self> {
        let table = src.tensor(TABLE, src.dims(TABLE)?)?;
        let hash = Hash::new(&src, s, table.rows)?;
        let format = table.encoding.packed(table.cols)?;
        let f = FORMATS[format as usize];
        let stride = table.cols / f.block * f.bytes;
        let bytes = CHUNK * s.hidden * 2;
        let size = table
            .rows
            .checked_mul(stride)
            .ok_or_else(|| anyhow::anyhow!("PLE table size overflow"))?;
        let capacity = if capacity == 0 {
            let spare = gpu.memory.budget.saturating_sub(gpu.memory.used.get());
            // At most one packed row per head for a 128K prompt. Leave
            // headroom for staging, lane state and the attention workspace.
            let target = (128 * 1024 * HEADS * stride).min(size);
            target.min(spare.saturating_sub(2 << 30).max(32 << 20))
        } else {
            usize::try_from(capacity)?
        };
        ensure!(capacity >= stride, "PLE budget cannot hold one row");
        let max = (capacity / stride).min(table.rows);
        let resident = max == table.rows;
        let cache = gpu.alloc(max * stride)?;
        if resident {
            let strip = ((32 << 20) / stride).max(1);
            for first in (0..max).step_by(strip) {
                let t = table.range(first, strip.min(max - first));
                if t.encoding == Encoding::Nvfp4 {
                    cache.write_at(first * stride, &crate::weights::nvfp4(t, format));
                } else {
                    cache.stage(first * stride, &t.raw()?)?;
                }
            }
        }
        let indices = gpu.upload(&(0..(CHUNK * HEADS) as u32).collect::<Vec<_>>())?;
        let staging = if resident {
            cache.clone()
        } else {
            gpu.alloc(CHUNK * HEADS * stride)?
        };
        let readers = if !resident && !table.bytes.is_empty() && table.encoding != Encoding::Nvfp4 {
            table.random_access();
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads((gpu.cores * 2).min(32))
                    .thread_name(|i| format!("bq-ple-{i}"))
                    .build()?,
            )
        } else {
            None
        };
        let file = if readers.is_some() {
            reader::Reader::open(&src, table.rows, stride)?
        } else {
            None
        };
        Ok(Self {
            file,
            src,
            hash,
            stride,
            resident,
            before: gpu.alloc(crate::state::MAX_LANES * 2 * 4)?,
            format,
            readers,
            kernel: format!("gguf_embed_{}", f.name),
            h: s.hidden,
            cache,
            keys: vec![],
            slots: HashMap::new(),
            next: 0,
            staging,
            indices,
            rows: scratch.alloc(bytes)?,
            key: scratch.alloc(bytes * 4)?,
            value: scratch.alloc(bytes)?,
            gated: scratch.alloc(bytes * 8)?,
            input: gpu.alloc(bytes * 4)?,
            hits: 0,
            reads: 0,
        })
    }

    pub fn reset(&mut self) {
        self.keys.clear();
        self.slots.clear();
        self.next = 0;
        self.hits = 0;
        self.reads = 0;
    }

    /// Tree positions must inherit the last two tokens of their own parent.
    /// A sibling's text can never change their embedding.
    pub fn stage(&mut self, b: &Batch<'_>, histories: &[&[u32]]) -> Result<()> {
        ensure!(histories.len() == b.lanes(), "missing PLE history");
        if self.resident && b.decode {
            // The selector can still be writing the tree. Publish only
            // the two committed tokens preceding each pending anchor.
            for (i, history) in histories.iter().enumerate() {
                let mut previous = history
                    .iter()
                    .rev()
                    .copied()
                    .chain(std::iter::repeat(self.hash.eos));
                self.before
                    .write_at(i * 8, &[previous.next().unwrap(), previous.next().unwrap()]);
            }
            return Ok(());
        }
        let mut indices = Vec::with_capacity(b.n * HEADS);
        for (i, history) in histories.iter().enumerate() {
            let mut prior = [self.hash.eos; 2];
            for (v, &id) in prior
                .iter_mut()
                .zip(history.iter().rev().take_while(|&&id| id != self.hash.eos))
            {
                *v = id;
            }
            let layout = b.layout.get::<SplashLaneRows>(i);
            let first = layout.first as usize;
            ensure!(
                first * HEADS == indices.len() && first + layout.rows as usize <= b.n,
                "invalid PLE row layout"
            );
            let mut tree = [[0; 2]; VERIFY];
            for r in 0..layout.rows as usize {
                let id = b.ids.get::<u32>(first + r);
                if b.decode && r > 0 {
                    let parent = b.tree.get::<SplashTreeRow>(first + r).parent as usize;
                    ensure!(parent < r, "invalid PLE tree");
                    prior = tree[parent];
                }
                prior = self.hash.append(id, prior, &mut indices);
                if b.decode {
                    tree[r] = prior;
                }
            }
        }
        // draft_verify_rows pads a short tree with lane zero's anchor.
        // These rows have no KV destination but the pre-encoded target
        // still gathers their embedding, including all PLE heads.
        if b.decode && indices.len() >= HEADS {
            while indices.len() < b.n * HEADS {
                indices.extend_from_within(..HEADS);
            }
        }
        ensure!(indices.len() == b.n * HEADS, "inconsistent PLE batch size");
        if self.resident {
            self.indices.write(&indices);
            return Ok(());
        }
        let table = self.src.tensor(TABLE, self.src.dims(TABLE)?)?;
        let size = self.stride;
        let max = self.cache.len / size;
        // Read all hits before choosing victims. Multiple hashes in this
        // step may reference the same n-gram, or exceed a tiny row cache.
        let mut new = HashMap::new();
        let mut absent = Vec::new();
        let mut places = Vec::new();
        for (i, idx) in indices.into_iter().enumerate() {
            if let Some(&slot) = self.slots.get(&idx) {
                self.hits += 1;
                self.staging
                    .view(i * size, size)
                    .copy_from(&self.cache.view(slot * size, size), size);
            } else {
                let row = *new.entry(idx).or_insert_with(|| {
                    absent.push(idx);
                    absent.len() - 1
                });
                places.push((i, row));
            }
        }
        if absent.is_empty() {
            return Ok(());
        }
        self.hits += (places.len() - absent.len()) as u64;
        self.reads += absent.len() as u64;
        let mut gathered = vec![0u8; absent.len() * size];
        if let (Some(pool), Some(file)) = (&self.readers, &self.file) {
            pool.install(|| {
                gathered
                    .par_chunks_mut(size)
                    .zip(&absent)
                    .try_for_each(|(to, &row)| file.read(row, to))
            })?;
        } else if let Some(pool) = &self.readers {
            // Only immutable mapped bytes and disjoint temporary rows
            // enter the I/O workers. The owner retains all Metal objects.
            let src = table.bytes;
            ensure!(src.len() / table.rows == size, "invalid PLE row size");
            let read = |(dst, idx): (&mut [u8], &u32)| {
                let start = *idx as usize * size;
                dst.copy_from_slice(&src[start..start + size]);
            };
            if absent.len() < 4 {
                gathered.chunks_mut(size).zip(&absent).for_each(read);
            } else {
                pool.install(|| gathered.par_chunks_mut(size).zip(&absent).for_each(read));
            }
        } else {
            for (dst, &idx) in gathered.chunks_mut(size).zip(&absent) {
                let row = table.range(idx as usize, 1);
                if row.encoding == Encoding::Nvfp4 {
                    dst.copy_from_slice(&crate::weights::nvfp4(row, self.format));
                } else {
                    dst.copy_from_slice(&row.raw()?);
                }
            }
        }
        for (idx, row) in absent.into_iter().zip(gathered.chunks_exact(size)) {
            let slot = self.next;
            self.next = (slot + 1) % max;
            if slot == self.keys.len() {
                self.keys.push(idx);
            } else {
                self.slots.remove(&self.keys[slot]);
                self.keys[slot] = idx;
            }
            self.slots.insert(idx, slot);
            self.cache.write_at(slot * size, row);
        }
        for (i, row) in places {
            self.staging
                .write_at(i * size, &gathered[row * size..(row + 1) * size]);
        }
        Ok(())
    }

    pub fn run(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        l: &Layer,
        b: &Batch<'_>,
        streams: &Buf,
    ) -> Result<()> {
        let (h, n) = (self.h, b.n);
        let rows = (n * HEADS) as u32;
        if self.resident && b.decode {
            self.hash.tree(
                p,
                b.lanes(),
                n,
                [&b.ids, &b.tree, &b.layout, &self.before, &self.indices],
            )?;
        }
        p.call(
            self.kernel.as_str(),
            (n * h).div_ceil(256),
            256,
            &[&self.indices, &self.staging, &self.rows],
            &GgufEmbedParams {
                rows,
                vocabulary: if self.resident {
                    (self.cache.len / self.stride) as u32
                } else {
                    rows
                },
                hidden: (h / HEADS) as u32,
            },
        )?;
        w.linear
            .mul(p, n, &self.rows, &l["ple_key.weight"], &self.key)?;
        w.linear
            .mul(p, n, &self.rows, &l["ple_value.weight"], &self.value)?;
        let args = NgramEmbeddingParams {
            rows: n as u32,
            hidden: h as u32,
            streams: 4,
            taps: 4,
            dilation: 3,
            ..Default::default()
        };
        p.call(
            "ngram_embedding_gate_f32",
            n,
            256,
            &[
                &self.key,
                &self.value,
                streams,
                &l["ple_norm_key.weight"],
                &l["ple_norm_query.weight"],
                &l["ple_norm_conv.weight"],
                &self.gated,
                &self.input,
            ],
            &args,
        )?;
        let (tables, extra) = if b.decode {
            (&b.aux_in, 0)
        } else {
            (&b.aux, HISTORY)
        };
        p.call(
            Kernel::from("ngram_embedding_conv_f32").extra(&[tables]),
            (b.bound + extra, h / 64, b.lanes()),
            256,
            &[
                &self.input,
                &l["ple_conv1d.weight"],
                &self.gated,
                streams,
                &b.layout,
                &b.tree,
            ],
            &NgramEmbeddingParams {
                tree: b.decode as u32,
                sequences: b.lanes() as u32,
                ..args
            },
        )?;
        for lane in &b.seq {
            if let Some((rows, saved)) = lane.capture {
                let offset = b.geom().aux();
                p.call(
                    "ngram_embedding_history",
                    (HISTORY, h / 64),
                    256,
                    &[
                        &self.input.at(lane.first * h * 8),
                        &lane.state.current().at(offset),
                        &saved.cell.at(offset),
                    ],
                    &NgramEmbeddingParams {
                        rows: rows as u32,
                        ..args
                    },
                )?;
            }
        }
        Ok(())
    }

    pub fn fold(&self, p: &mut Compute<'_>, f: &super::Fold<'_>) -> Result<()> {
        let params = NgramEmbeddingParams {
            rows: f.step as u32,
            hidden: self.h as u32,
            streams: 4,
            taps: 4,
            dilation: 3,
            sequences: 1,
            fold_rows: f.rows as u32,
            ..Default::default()
        };
        p.call(
            Kernel::from("ngram_embedding_commit").inline(&f.aux()),
            (HISTORY, self.h / 64),
            256,
            &[&self.input, &f.path, &f.layout],
            &params,
        )
    }

    pub fn commit(&self, p: &mut Compute<'_>, b: &Batch<'_>) -> Result<()> {
        let params = NgramEmbeddingParams {
            rows: b.n as u32,
            hidden: self.h as u32,
            streams: 4,
            taps: 4,
            dilation: 3,
            sequences: b.lanes() as u32,
            ..Default::default()
        };
        p.call(
            Kernel::from("ngram_embedding_commit").extra(&[&b.aux]),
            (HISTORY, self.h / 64, b.lanes()),
            256,
            &[&self.input, &b.paths, &b.layout],
            &params,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn resident_ple_follows_each_branch() -> Result<()> {
        let shape = Layout::for_family(bq_core::Family::Qwen4);
        let gpu = Gpu::for_model(1 << 30, Some((shape, false)))?;
        let hash = Hash {
            eos: 99,
            multiply: [2147483647, 32452843, 982451653],
            offsets: std::array::from_fn(|i| i as u64 * 512),
            sizes: std::array::from_fn(|i| 257 + i as u64),
        };
        // Lane zero branches twice. One branch ends its context with EOS.
        // The second lane has an EOS in its history. Rows 6 and 7 are padding.
        let ids = gpu.upload(&[7u32, 11, 99, 23, 29, 31, 0, 0])?;
        let tree = gpu.upload(
            &[
                (0, 0),
                (0, 1),
                (0, 1),
                (2, 2),
                (0, 0),
                (0, 1),
                (0, 0),
                (0, 0),
            ]
            .map(|(parent, depth)| SplashTreeRow {
                parent,
                depth,
                ..Default::default()
            }),
        )?;
        let layout = gpu.upload(&[
            SplashLaneRows { first: 0, rows: 4 },
            SplashLaneRows { first: 4, rows: 2 },
        ])?;
        let before = gpu.upload(&[5u32, 3, 99, 27])?;
        let out = gpu.alloc(8 * HEADS * 4)?;
        gpu.run(|p| hash.tree(p, 2, 8, [&ids, &tree, &layout, &before, &out]))?;
        let mut actual = [0u32; 8 * HEADS];
        out.read(&mut actual);

        let mut expected = Vec::new();
        let anchor = hash.append(7, [5, 3], &mut expected);
        hash.append(11, anchor, &mut expected);
        let cut = hash.append(99, anchor, &mut expected);
        hash.append(23, cut, &mut expected);
        let second = hash.append(29, [99; 2], &mut expected);
        hash.append(31, second, &mut expected);
        expected.extend_from_within(..HEADS);
        expected.extend_from_within(..HEADS);
        assert_eq!(actual.as_slice(), expected);
        Ok(())
    }
}
