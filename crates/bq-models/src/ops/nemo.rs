// SPDX-License-Identifier: Apache-2.0
// Derived from Splash 1.9.3 NemoChonkTarget, DeltaProduct and TokenIndexer.
//! Nano's residual streams, delta-product recurrence and indexed attention.
use super::{attention, Epilogue, Linear, Work};
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, Sequence, CHUNK, PAGE, VERIFY},
    weights::{Layer, Model},
};
use anyhow::Result;

const HEADS: usize = 24;
const DELTA: usize = 1536;
const PACKED: usize = 18560;
const SELECTED: usize = 2048;
pub(super) const SPECIALIZE: [u32; 2] = [HEADS as u32, PACKED as u32];

type Factors = [f32; 4];

struct Stream {
    read: Factors,
    keep: Factors,
    gain: Factors,
}
fn read(layer: &Layer, stem: &str) -> Factors {
    let mut v = [0.; 4];
    layer[&format!("hc_{stem}_read.weight")].read(&mut v[..3]);
    v
}
impl Stream {
    fn load(l: &Layer, name: &str) -> Self {
        let mut keep = [1.; 4];
        let mut gain = [0.; 4];
        let mut mix = [0f32; 9];
        l[&format!("hc_{name}_mix.weight")].read(&mut mix);
        for i in 0..3 {
            keep[i] = mix[4 * i];
        }
        l[&format!("hc_{name}_write.weight")].read(&mut gain[..3]);
        Self {
            read: read(l, name),
            keep,
            gain,
        }
    }
}
struct Streams {
    mixer: Stream,
    ffn: Option<Stream>,
    expert: Option<Factors>,
}
#[derive(Clone, Copy)]
struct Updates {
    keep: Factors,
    gain: [Factors; 2],
    count: u32,
}
impl Updates {
    fn after(mixer: &Stream, ffn: Option<&Stream>) -> Self {
        let mut x = Self {
            keep: mixer.keep,
            gain: [mixer.gain, [0.; 4]],
            count: 1,
        };
        if let Some(f) = ffn {
            for i in 0..3 {
                x.keep[i] *= f.keep[i];
                x.gain[0][i] *= f.keep[i];
            }
            x.gain[1] = f.gain;
            x.count = 2;
        }
        x
    }
}

pub(crate) struct Nemo {
    layers: Vec<Streams>,
    readout: Factors,
    streams: Buf,
    latent: Buf,
    inner: Buf,
    packed: Buf,
    hidden: Buf,
    outputs: Buf,
    blocks: Buf,
    queries: Buf,
    projected: Buf,
    scores: Buf,
    selected: Buf,
    partials: Buf,
    stats: Buf,
}

impl Nemo {
    pub fn new(gpu: &Gpu, model: &Model, lanes: usize) -> Result<Self> {
        let layers = model
            .layers
            .iter()
            .map(|l| Streams {
                mixer: Stream::load(l, "attn"),
                ffn: l.get("ffn_norm.weight").map(|_| Stream::load(l, "ffn")),
                expert: l.get("hc_moe_read.weight").map(|_| read(l, "moe")),
            })
            .collect();
        let splits = lanes * VERIFY * 16 * 16;
        Ok(Self {
            layers,
            readout: read(&model.head, "head"),
            streams: gpu.alloc(CHUNK * 3 * 3072 * 2)?,
            latent: gpu.alloc(CHUNK * 768 * 2)?,
            inner: gpu.alloc(CHUNK * 12288 * 2)?,
            packed: gpu.alloc(CHUNK * PACKED * 2)?,
            hidden: gpu.alloc(CHUNK * 4096 * 2)?,
            outputs: gpu.alloc(CHUNK * DELTA * 2)?,
            blocks: gpu.alloc(16 * HEADS * 35344)?,
            queries: gpu.alloc(CHUNK * 512 * 4)?,
            projected: gpu.alloc((CHUNK + 15) * 132 * 4)?,
            scores: gpu.alloc(CHUNK * size_of::<TokenIndexScores>())?,
            selected: gpu.alloc(CHUNK * SELECTED * 4)?,
            partials: gpu.alloc(splits * 256 * 4)?,
            stats: gpu.alloc(splits * 8)?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        b: &Batch<'_>,
        updates: Updates,
        store: bool,
        reads: &[(Factors, &Buf, &Buf)],
    ) -> Result<()> {
        let mut args = StreamMixParams {
            keep: updates.keep,
            gain: updates.gain,
            storage_rows: b.n.next_multiple_of(32) as u32,
            ..Default::default()
        };
        let mut bindings = [&self.streams; 11];
        bindings[1] = &w.branch;
        bindings[2] = &w.hidden[0];
        for (i, &(f, norm, dst)) in reads.iter().enumerate() {
            args.read[i] = f;
            bindings[3 + 4 * i] = norm;
            bindings[4 + 4 * i] = dst;
        }
        let n = reads.len() as u32;
        let name = if b.decode {
            "stream_mix_f32"
        } else {
            "stream_mix"
        };
        p.call(
            Kernel::from(name).constants(&[
                3072,
                0,
                3,
                updates.count,
                n,
                store as u32,
                0,
                (1 << n) - 1,
            ]),
            b.n,
            256,
            &bindings,
            &args,
        )
    }

    pub fn forward(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        m: &Model,
        b: &Batch<'_>,
        embed: Option<&Buf>,
    ) -> Result<()> {
        let n = b.n;
        let lin = &w.linear;
        if embed.is_none() {
            Linear::embed(p, &m.head["embedding"], &b.ids, &w.hidden[0], n)?;
        }
        let name = if b.decode {
            "hyper_connection_init_f32"
        } else {
            "hyper_connection_init"
        };
        p.call(
            name,
            (n, 12),
            256,
            &[embed.unwrap_or(&w.hidden[0]), &self.streams],
            &HyperConnectionParams {
                rows: n as u32,
                hidden: 3072,
                streams: 3,
                ..Default::default()
            },
        )?;
        let mut updates = Updates {
            keep: [1.; 4],
            gain: [[0.; 4]; 2],
            count: 0,
        };
        let (mut attn, mut delta) = (0, 0);
        let router = &w.hidden[1];
        let output = &w.hidden[0];
        for (i, (l, f)) in m.layers.iter().zip(&self.layers).enumerate() {
            let first = (f.mixer.read, &l["attn_norm.weight"].data, &w.norm);
            if let Some(factors) = f.expert {
                self.mix(
                    p,
                    w,
                    b,
                    updates,
                    true,
                    &[first, (factors, &l["ffn_pre_exp_norm.weight"], router)],
                )?;
                lin.mul(p, n, router, &l["ffn_latent_down.weight"], &self.latent)?;
            } else {
                self.mix(p, w, b, updates, true, &[first])?;
            }
            w.capture(p, b, i, &w.norm)?;
            if l.get("conv").is_some() {
                self.delta(p, w, l, b, delta)?;
                delta += 1;
            } else {
                self.attend(p, w, l, b, attn)?;
                attn += 1;
            }
            lin.mul(p, n, &self.hidden, &l["attn_output.weight"], &w.branch)?;
            if let Some(ffn) = &f.ffn {
                self.mix(
                    p,
                    w,
                    b,
                    Updates::after(&f.mixer, None),
                    false,
                    &[(ffn.read, &l["ffn_norm.weight"], &w.norm)],
                )?;
                let (up, down) = if f.expert.is_some() {
                    ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
                } else {
                    ("ffn_up.weight", "ffn_down.weight")
                };
                lin.one(p, n, &w.norm, &l[up], &self.inner, Epilogue::Square, false)?;
                lin.mul(p, n, &self.inner, &l[down], output)?;
            }
            if f.expert.is_some() {
                let moe = w.moe.as_ref().unwrap();
                moe.routed(
                    p,
                    lin,
                    l,
                    n,
                    router,
                    &self.latent,
                    b.decode.then_some((&b.layout, b.lanes())),
                )?;
                moe.combine(p, n, None, &w.norm)?;
                lin.norm(
                    p,
                    n,
                    &w.norm,
                    &l["ffn_routed_norm.weight"],
                    &self.latent,
                    false,
                    1e-5,
                )?;
                lin.one(
                    p,
                    n,
                    &self.latent,
                    &l["ffn_latent_up.weight"],
                    output,
                    Epilogue::Residual(output),
                    false,
                )?;
            }
            updates = Updates::after(&f.mixer, f.ffn.as_ref());
        }
        self.mix(
            p,
            w,
            b,
            updates,
            true,
            &[(self.readout, &m.head["output_norm.weight"], &w.final_rows)],
        )?;
        w.capture(p, b, m.layers.len(), &w.final_rows)
    }

    fn delta(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        l: &Layer,
        b: &Batch<'_>,
        layer: usize,
    ) -> Result<()> {
        let g = b.geom();
        let state = if g.bf16_state { "_bf16_state" } else { "" };
        w.linear.project(
            p,
            b.n,
            &w.norm,
            &[
                (&l["attn_q.weight"], 0),
                (&l["attn_k.weight"], 3072),
                (&l["attn_v.weight"], 12288),
            ],
            &self.packed,
            PACKED,
            Epilogue::Plain,
            false,
        )?;
        w.linear.project(
            p,
            b.n,
            &w.norm,
            &[(&l["attn_gate.weight"], 16896), (&l["beta_alpha"], 18432)],
            &self.packed,
            PACKED,
            Epilogue::Plain,
            false,
        )?;
        if b.decode {
            let mut args = GDNDecodeBatchParams {
                layer: layer as u32,
                conv_layer_bytes: g.conv as u64,
                recurrent_layer_bytes: g.recurrent as u64,
                convolution_state_bytes: (g.conv * g.gdn) as u64,
                ..Default::default()
            };
            for (dst, s) in args.pending_path.iter_mut().zip(&b.seq) {
                *dst = s.state.pending;
            }
            let name = format!("delta_product_decode{state}");
            return p.call(
                Kernel::from(name.as_str())
                    .constants(&SPECIALIZE)
                    .extra(&[&b.gdn]),
                (HEADS, b.lanes()),
                256,
                &[
                    &self.packed,
                    &l["conv"],
                    &l["ssm_a.weight"],
                    &l["ssm_dt.bias"],
                    &l["ssm_norm.weight"],
                    &self.hidden,
                    &b.tree,
                    &b.layout,
                ],
                &args,
            );
        }
        let alu = if w.linear.quads { "" } else { "_alu" };
        let name = format!("delta_product_blocks{alu}{state}");
        for s in &b.seq {
            self.scan(p, l, s, layer, &name, w.linear.quads)?;
        }
        p.call(
            Kernel::from("delta_product_gate").constants(&SPECIALIZE),
            (3 * b.n).div_ceil(8),
            256,
            &[
                &self.outputs,
                &self.packed,
                &l["ssm_norm.weight"],
                &self.hidden,
            ],
            &GDNGatePrefillParams {
                flags: 0,
                rows: b.n as u32,
            },
        )
    }

    fn scan(
        &self,
        p: &mut Compute<'_>,
        l: &Layer,
        s: &Sequence<'_>,
        layer: usize,
        name: &str,
        quads: bool,
    ) -> Result<()> {
        let g = s.state.geom;
        let conv = layer * g.conv;
        let rec = g.gdn * g.conv + layer * g.recurrent;
        let mut source = s.state.current();
        let mut begin = 0;
        while begin < s.rows {
            let (end, dest) = match s.capture {
                Some((at, snap)) if at > begin && at < s.rows => (at, &snap.cell),
                _ => (s.rows, s.state.next()),
            };
            let n = end - begin;
            let packed = self.packed.at((s.first + begin) * PACKED * 2);
            let y = self.outputs.at((s.first + begin) * DELTA * 2);
            let mut prev = source.at(rec);
            let next = dest.at(rec);
            // Each run scans the preceding run while preparing the next
            // set of 16-token blocks. The last pass only drains the scan.
            for first in (0..n + 128).step_by(128) {
                let blocks = n.saturating_sub(first).min(128).div_ceil(16);
                let scans = if first == 0 {
                    0
                } else if quads {
                    96
                } else {
                    48
                };
                p.call(
                    Kernel::from(name).constants(&SPECIALIZE),
                    scans + blocks * HEADS,
                    128,
                    &[
                        &packed,
                        &l["conv"],
                        &source.at(conv),
                        &dest.at(conv),
                        &l["ssm_a.weight"],
                        &l["ssm_dt.bias"],
                        &self.blocks,
                        &prev,
                        &next,
                        &y,
                    ],
                    &DeltaProductPrefillParams {
                        tokens: n as u32,
                        first: first as u32,
                    },
                )?;
                if first > 0 {
                    prev = next.clone();
                }
            }
            if let Some((_, snap)) = s.capture.filter(|(at, _)| *at == s.rows && end == s.rows) {
                for (offset, size) in [(conv, g.conv), (rec, g.recurrent)] {
                    p.call(
                        "state_copy",
                        size.div_ceil(4096),
                        256,
                        &[&dest.at(offset), &snap.cell.at(offset)],
                        &StateCodecParams {
                            state_layer_bytes: size as u64,
                            codes_layer_bytes: size as u64,
                            threads_per_layer: (size / 16) as u32,
                            ..Default::default()
                        },
                    )?;
                }
            }
            source = dest;
            begin = end;
        }
        Ok(())
    }

    fn attend(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        l: &Layer,
        b: &Batch<'_>,
        layer: usize,
    ) -> Result<()> {
        let g = b.geom();
        let end = b.seq.iter().map(|s| s.pos + s.rows).max().unwrap();
        let picks = end > SELECTED;
        let mut args = TokenIndexerParams {
            hidden: 3072,
            selected: SELECTED as u32,
            selects: picks as u32,
            index_offset: (g.index_page * layer) as u32,
            trees: b.decode as u32,
            first_position: b.positions(),
            ..Default::default()
        };
        let grid = (b.bound, b.lanes());
        let x = &w.norm;
        let lin = &w.linear;
        if picks {
            p.call(
                "norm_layer_bf16_input",
                b.n,
                256,
                &[
                    x,
                    &l["indexer.q_norm.weight"],
                    &l["indexer.q_norm.bias"],
                    &self.hidden,
                ],
                &LayerNormParams {
                    width: 3072,
                    epsilon: 1e-6,
                },
            )?;
            lin.float(
                p,
                b.n,
                &self.hidden,
                &l["indexer.attn_q_b.weight"],
                &self.queries,
                512,
                0,
                true,
            )?;
        }
        lin.float(
            p,
            b.n,
            x,
            &l["indexer.attn_k.weight"],
            &self.projected,
            132,
            0,
            true,
        )?;
        p.call(
            Kernel::from("token_index_project").extra(&[&b.indices]),
            grid,
            128,
            &[
                x,
                &l["indexer.proj.weight"],
                &l["indexer.k_norm.weight"],
                &l["indexer.k_norm.bias"],
                &self.queries,
                &self.projected,
                &b.layout,
            ],
            &args,
        )?;
        if picks {
            args.bounded = (end > 6144) as u32;
            args.bounding = 112;
            let pages = end.div_ceil(PAGE);
            let rows = b.bound.div_ceil(64);
            let tree = if b.decode { &b.tree } else { &b.layout };
            let tiles = |steps: usize| {
                (
                    steps.min((256 / (rows * b.lanes())).max(steps / 8 + 1)),
                    rows,
                    b.lanes(),
                )
            };
            let score = [&self.projected, &b.layout, &self.scores];
            let table = [&b.indices];
            if args.bounded != 0 {
                p.call(
                    Kernel::from("token_index_sample").extra(&table),
                    tiles(pages.div_ceil(PAGE)),
                    256,
                    &score,
                    &args,
                )?;
                p.call(
                    "token_index_bound",
                    grid,
                    512,
                    &[&b.layout, &self.scores],
                    &args,
                )?;
                p.call(
                    Kernel::from("token_index_shortlist").extra(&table),
                    tiles(pages),
                    256,
                    &[&self.projected, &b.layout, tree, &self.scores],
                    &args,
                )?;
            } else {
                p.call(
                    Kernel::from("token_index_score").extra(&table),
                    tiles(pages),
                    256,
                    &score,
                    &args,
                )?;
            }
            p.call(
                Kernel::from("token_index_select").extra(&table),
                grid,
                512,
                &[
                    &self.projected,
                    &b.layout,
                    tree,
                    &self.scores,
                    &self.selected,
                ],
                &args,
            )?;
        }

        lin.project(
            p,
            b.n,
            x,
            &[
                (&l["attn_q.weight"], 0),
                (&l["attn_k.weight"], 4096),
                (&l["attn_v.weight"], 4352),
            ],
            &self.packed,
            4608,
            Epilogue::Plain,
            false,
        )?;
        let name = format!("token_attention_store_{}", g.kv);
        p.call(
            Kernel::from(name.as_str()).extra(&[&b.pages]),
            grid,
            256,
            &[&self.packed, &b.layout],
            &attention::rows(b, layer),
        )?;
        let params = TokenAttentionParams {
            kv: g.kv_layer(layer),
            selected: SELECTED as u32,
            parts: 16,
            writes_table: 0,
            first_position: args.first_position,
        };
        let positions = if picks { &self.selected } else { &b.layout };
        if b.decode {
            let name = format!("token_attention_split_{}", g.kv);
            p.call(
                Kernel::from(name.as_str()).extra(&[&b.pages]),
                (end.min(SELECTED).div_ceil(128), b.bound, b.lanes()),
                256,
                &[
                    &self.packed,
                    positions,
                    &b.layout,
                    &b.tree,
                    &self.partials,
                    &self.stats,
                ],
                &params,
            )?;
            p.call(
                "token_attention_reduce",
                grid,
                256,
                &[
                    &self.partials,
                    &self.stats,
                    &b.layout,
                    &b.tree,
                    &self.hidden,
                    &self.hidden,
                    &self.hidden,
                ],
                &params,
            )
        } else {
            let suffix = if lin.quads { "" } else { "_pairs" };
            let name = format!("token_attention_rows_{}{suffix}", g.kv);
            p.call(
                Kernel::from(name.as_str()).extra(&[&b.pages]),
                grid,
                256,
                &[&self.packed, positions, &b.layout, &self.hidden],
                &params,
            )
        }
    }
}
