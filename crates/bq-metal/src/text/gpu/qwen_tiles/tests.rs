use super::*;
use crate::text::{
    gpu::{get, put, Region},
    state::{BLOCK, DELTA, MATRIX, SHORT_PROMPT},
    tree::Paths,
    Activations, KvFormat, State, CONV_RING, DRAFT_RING, DRAFT_WINDOW,
};
use objc2_metal::MTLBuffer;
use std::collections::BTreeMap;

fn device() -> Result<Option<Gpu>> {
    let mut g = Gpu::with_activations(KvFormat::Bf16, Activations::Bf16)?;
    if !g.supports_gguf_tiles() {
        return Ok(None);
    }
    g.enable_qwen_tiles()?;
    Ok(Some(g))
}

fn bf16s(b: &Buffer, count: usize) -> Vec<u16> {
    let mut data = Vec::new();
    Region {
        buffer: b,
        offset: 0,
        len: count * 2,
    }
    .append(&mut data);
    data.as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect()
}

#[test]
fn prefill_residency_only_tracks_draft_allocations() -> Result<()> {
    use objc2::runtime::ProtocolObject;
    use objc2_metal::MTLResidencySet;

    let Some(mut g) = device()? else {
        return Ok(());
    };
    assert!(g.draft_weights.is_none());
    g.begin_draft_weights();
    let Some(set) = &g.draft_weights else {
        return Ok(());
    };
    let table = g.floats(256)?;
    g.track_draft_weight(&table);
    let packed = |kind: Kind, draft| {
        let data = vec![0u8; kind.stride(256)? * 128];
        g.pack_tiles(Matrix::new(&data, kind, 256, 128)?, 128, None, draft)
    };
    let draft = packed(Kind::BF16, true)?;
    g.commit_draft_weights();
    let target = packed(Kind::Q8_0, false)?;
    assert_eq!(set.allocationCount(), 2);
    assert!(set.containsAllocation(ProtocolObject::from_ref(&*table)));
    assert!(set.containsAllocation(ProtocolObject::from_ref(&*draft.data)));
    assert!(!set.containsAllocation(ProtocolObject::from_ref(&*target.data)));
    Ok(())
}

#[test]
fn replay_boundaries_and_padded_prompt_groups() {
    use crate::text::state::prompt_tail;
    assert_eq!(prompt_tail(0), 0);
    assert_eq!(prompt_tail(SHORT_PROMPT), SHORT_PROMPT);
    assert_eq!(prompt_tail(SHORT_PROMPT + 1), 1);
    assert_eq!(prompt_tail(2048 + BLOCK), 0);
    for n in 1..=QWEN_TILE_BATCH {
        let (full, groups) = super::super::gguf_tiles::prompt_groups(n);
        let padded = full * 48 + (groups - full) * 32;
        assert!(padded >= n && padded <= QWEN_TILE_BATCH && padded - n < 32);
    }
}

#[test]
fn merged_attention_lists_cover_each_rows_selected_blocks_once() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    // Exercise the first sparse row, ties including a bin larger than
    // the candidate scratch, and the maximum context's final bitmap word.
    for (start, n) in [(2047usize, 7usize), (131_072, 6), (132_092, 4)] {
        let words = (start + n).div_ceil(128);
        let stride = ((start + n) / 4).next_multiple_of(32);
        let mut scores = vec![0f32; stride * n];
        let mut expected = vec![BTreeMap::<u32, u32>::new(); n.div_ceil(4)];
        for row in 0..n {
            let tokens = start + row + 1;
            let complete = tokens / 4;
            let mut mark = |k: u32| *expected[row / 4].entry(k).or_default() |= 1 << (row % 4);
            let mut ids: Vec<_> = (0..complete).collect();
            for &i in &ids {
                scores[row * stride + i] = match row % 3 {
                    0 => 0.,
                    1 => (i * 1091 % 739) as f32,
                    _ => 1. + ((i * 61 + row * 29) % 65537) as f32 / 131072.,
                };
            }
            ids.sort_by_key(|&i| std::cmp::Reverse(scores[row * stride + i].to_bits()));
            for &k in ids.iter().take(512) {
                mark(k as u32);
            }
            if tokens % 4 != 0 {
                mark(complete as u32);
            }
        }
        let scores = g.metal.upload(&scores)?;
        let scratch = g.floats(n * words)?;
        let output = g.floats(n.div_ceil(4) * 2112)?;
        g.execute_paths(n, &Paths::default(), Phase::Prefill, |p| {
            p.grid(
                "qwen_index_select",
                (n, 1),
                32,
                &[&scores, &scratch],
                &[start as u32, 0, n as u32, stride as u32, words as u32],
            );
            p.grid(
                "qwen_lists",
                (n.div_ceil(4), 1),
                8,
                &[&scratch, &output],
                &[start as u32, n as u32, 0, 0],
            );
        })?;
        for (group, entries) in expected.iter().enumerate() {
            let mut actual = vec![0.; 1 + entries.len()];
            get(&output, group * 2112, &mut actual);
            assert_eq!(actual[0].to_bits() as usize, entries.len());
            for (word, (&block, &mask)) in actual[1..].iter().zip(entries) {
                assert_eq!(word.to_bits(), block << 8 | mask);
            }
        }
    }
    Ok(())
}

#[test]
fn prefill_index_scores_match_all_four_scalar_heads_including_the_tail() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let (start, offset, rows) = (2011usize, 64usize, 69usize);
    let end = start + offset + rows;
    let stride = (end / 4).next_multiple_of(32);
    // Small integers are exactly representable both in BF16 and in
    // FP32 dot products. Non-pooled KV slots are intentionally nonzero.
    let value = |i: usize| ((i * 37 + i / 19) % 23) as i32 - 11;
    let bits = |i| ((value(i) as f32).to_bits() >> 16) as u16;
    let q = g.metal.upload(
        &(0..(offset + rows).next_multiple_of(64) * 512)
            .map(bits)
            .collect::<Vec<_>>(),
    )?;
    let kv = g
        .metal
        .upload(&(0..end * 1152).map(bits).collect::<Vec<_>>())?;
    let scores = g.floats(stride * rows)?;
    g.execute_paths(rows, &Paths::default(), Phase::Prefill, |p| {
        p.grid(
            "qwen_index_scores",
            (3, rows.div_ceil(64)),
            8,
            &[&q, &kv, &scores],
            &[start as u32, offset as u32, rows as u32, stride as u32, 0],
        );
    })?;
    let mut actual = vec![0.; stride * rows];
    get(&scores, 0, &mut actual);
    for row in 0..rows {
        for b in 0..(start + offset + row + 1) / 4 {
            let key = (4 * b + 3) * 1152 + 1024;
            let expected = (0..4)
                .map(|h| {
                    let query = (offset + row) * 512 + h * 128;
                    (0..128)
                        .map(|j| value(query + j) * value(key + j))
                        .sum::<i32>()
                        .max(0)
                })
                .sum::<i32>();
            assert_eq!(
                actual[row * stride + b],
                expected as f32,
                "row {row}, block {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn draft_window_wraps_without_overwriting_committed_keys() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let data: Vec<u16> = (0..DRAFT_RING * 512)
        .map(|i| ((i * 31 + i / 503) % 0x7f00) as u16)
        .collect();
    let ring = g.metal.upload(&data)?;
    let staged = g.floats(DRAFT_WINDOW * 256)?;
    for start in [7usize, DRAFT_WINDOW + 37, DRAFT_RING + 5] {
        let live = start.min(DRAFT_WINDOW);
        g.execute(8, |p| {
            p.grid(
                "qwen_draft_window",
                (live.div_ceil(128) * 8, 2),
                8,
                &[&ring, &staged],
                &[start as u32],
            );
        })?;
        let window = bf16s(&staged, DRAFT_WINDOW * 512);
        for i in start - live..start {
            for c in 0..256 {
                let h = c / 128;
                let pos = i % DRAFT_WINDOW;
                let key = (h * DRAFT_WINDOW + pos) * 128 + c % 128;
                let value = (256 + c) * DRAFT_WINDOW + pos;
                assert_eq!(window[key], data[i % DRAFT_RING * 512 + c]);
                assert_eq!(window[value], data[i % DRAFT_RING * 512 + 256 + c]);
            }
        }
    }
    assert_eq!(bf16s(&ring, data.len()), data);
    Ok(())
}

#[test]
fn compact_vocabulary_keeps_the_leading_and_special_token_planes() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    const WIDTH: usize = 2048;
    let mut raw: Vec<u8> = (0..Kind::Q6K.stride(WIDTH)? * 256)
        .map(|i| (i * 11 + i / 83) as u8)
        .collect();
    for chunk in raw.as_chunks_mut::<210>().0.iter_mut() {
        chunk[208..].copy_from_slice(&0x1800u16.to_le_bytes());
    }
    let w = g.pack_tiles(Matrix::new(&raw, Kind::Q6K, WIDTH, 256)?, 256, None, false)?;
    let planes = w.planes.unwrap();
    let x: Vec<u16> = (0..WIDTH * 8).map(|i| 0x3a00 + (i % 1021) as u16).collect();
    let x = g.metal.upload(&x)?;
    let scratch = g.tiles.as_ref().unwrap();
    let project = |gap: usize| -> Result<Vec<f32>> {
        let cols = 256 - gap;
        let mut result = vec![0.; 7 * cols];
        let y = g.floats(result.len())?;
        g.execute(8, |p| {
            p.grid(
                "ink_prepare",
                (64, 1),
                4,
                &[&x, &scratch.table, &scratch.sums],
                &[2048, 1, 7],
            );
            p.grid(
                "qwen_draft_vocab",
                (cols / 64, 1),
                4,
                &[&w.data, &scratch.table, &scratch.sums, &y],
                &[7, cols as u32, 64, gap as u32, planes.second, planes.meta],
            );
        })?;
        get(&y, 0, &mut result);
        Ok(result)
    };
    let full = project(0)?;
    let reduced = project(128)?;
    assert!(full.iter().any(|x| *x != 0.));
    for (row, short) in full
        .as_chunks::<256>()
        .0
        .iter()
        .zip(reduced.as_chunks::<128>().0)
    {
        assert_eq!(&row[..64], &short[..64]);
        assert_eq!(&row[192..], &short[64..]);
    }
    let mut ids = vec![0u32; 32];
    ids[0] = 63;
    ids[2] = 64;
    ids[4] = 127;
    ids[6] = u32::MAX;
    let ranked = g.metal.upload(&ids)?;
    g.execute(1, |p| {
        p.dispatch("qwen_draft_ids", 1, 1, &[&ranked], &[1, 128, 64, 128])
    })?;
    let mut dst = [0.; 8];
    get(&ranked, 0, &mut dst);
    assert_eq!(dst.map(f32::to_bits), [63, 0, 192, 0, 255, 0, u32::MAX, 0]);
    Ok(())
}

// Undo the eight-row Q8 register layout for a single output row.
fn projected_row(table: &[u16], row: usize) -> Vec<u16> {
    (0..4096)
        .map(|i| {
            let k = i % 64;
            let f = 4 * (k / 32) + 2 * (k / 16 % 2) + k / 2 % 2;
            let j = 2 * (k / 4 % 4) + k % 2;
            table[i / 64 * 512 + ((f / 4 * 8 + j) * 4 + row / 2) * 8 + (f % 4) * 2 + row % 2]
        })
        .collect()
}

#[test]
fn delayed_gdn_fold_matches_serial_decode_after_a_sibling_wins() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let mut s = State::new(&g, 64, true, KvFormat::Bf16)?;
    s.delta.truncate(1);
    s.conv.truncate(1);
    s.kv.clear();
    s.draft.clear();
    assert_eq!(s.delta[0].length(), 2 * MATRIX * 4);
    let packed: Vec<f32> = (0..12288 * 9usize)
        .map(|i| ((i * 89 + i / 139) % 251) as f32 / 128. - 1.)
        .collect();
    let ba: Vec<f32> = (0..64 * 9usize)
        .map(|i| (i % 47) as f32 / 32. - 0.7)
        .collect();
    let taps: Vec<f32> = (0..8192 * 4usize)
        .map(|i| (i % 17) as f32 / 16. - 0.6)
        .collect();
    let conv = g.metal.upload(&taps)?;
    let a = g.metal.upload(&[-0.12f32; 32])?;
    let bias = g.metal.upload(&[0.05f32; 32])?;
    let norm = g.metal.upload(&[1f32; 128])?;
    let initial: Vec<f32> = (0..DELTA).map(|i| (i % 79) as f32 / 128. - 0.3).collect();
    let prior: Vec<f32> = (0..CONV_RING * 8192)
        .map(|i| (i % 37) as f32 / 64. - 0.5)
        .collect();
    let reset = |s: &mut State| {
        put(&s.delta[0], 0, &initial);
        put(&s.conv[0], 0, &prior);
        s.tiled = Some(Default::default());
    };
    let decode =
        |s: &State, pos: usize, rows: std::ops::Range<usize>, paths: &Paths| -> Result<Vec<u16>> {
            let n = rows.len();
            let x = g
                .metal
                .upload(&packed[12288 * rows.start..12288 * rows.end])?;
            let z = g.metal.upload(&ba[64 * rows.start..64 * rows.end])?;
            g.execute_paths(n, paths, Phase::Decode, |p| {
                p.grid(
                    "qwen_gdn_decode",
                    (32, 1),
                    16,
                    &[
                        &x,
                        &z,
                        &conv,
                        &s.conv[0],
                        &a,
                        &bias,
                        &norm,
                        &s.delta[0],
                        p.qwen_table(),
                    ],
                    &[pos as u32, n as u32, s.tiled.unwrap().pending],
                );
            })?;
            Ok(bf16s(&g.tiles.as_ref().unwrap().table, 8 * 4096))
        };
    let parents = [0, 0, 0, 1, 3, 2, 5, 0];
    let path = [0, 2, 5, 6];
    let start = CONV_RING - 2;
    reset(&mut s);
    let batch = decode(&s, start, 0..8, &Paths::new(&parents))?;
    s.commit(start, &path);
    assert_eq!(s.tiled.unwrap().pending, (1 << 2) | (1 << 5) | (1 << 6));
    let next = decode(&s, start + path.len(), 8..9, &Paths::default())?;
    let mut expected = vec![0.; DELTA];
    get(&s.delta[0], 0, &mut expected);
    reset(&mut s);
    for (depth, &row) in path.iter().chain([&8]).enumerate() {
        let output = decode(&s, start + depth, row..row + 1, &Paths::default())?;
        let actual = projected_row(&output, 0);
        assert!(actual.iter().any(|&v| v != 0));
        let wanted = if row == 8 {
            projected_row(&next, 0)
        } else {
            projected_row(&batch, row)
        };
        assert!(actual == wanted, "different GDN output at row {row}");
    }
    let mut actual = vec![0.; DELTA];
    get(&s.delta[0], 0, &mut actual);
    assert!(actual == expected, "accepted GDN states diverged");
    Ok(())
}

fn q80(g: &Gpu, cols: usize, rows: usize, seed: usize) -> Result<Linear> {
    let mut data: Vec<u8> = (0..Kind::Q8_0.stride(cols)? * rows)
        .map(|i| (i * seed + i / 127 + i / 23) as u8)
        .collect();
    for (i, block) in data.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        block[..2].copy_from_slice(&(0x1400 + (i % 1024) as u16).to_le_bytes());
    }
    g.pack_tiles(
        Matrix::new(&data, Kind::Q8_0, cols, rows)?,
        rows,
        None,
        false,
    )
}

#[test]
fn final_fragment_of_a_large_expert_keeps_the_matrix_rounding_order() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    // All 34 rows use the shared Q8_0 expert. The final pair must follow
    // the same reduction order as identical rows in the preceding tile.
    let gu = q80(&g, 2048, 512, 73)?;
    let down = q80(&g, 512, 2048, 103)?;
    let (a, b) = (gu.planes.unwrap(), down.planes.unwrap());
    let params = [0, 0, 0, 0, a.second, a.meta, b.second, b.meta, 1];
    let source: Vec<u16> = (0..34 * 2048)
        .map(|i| 0x3b00 + (((i % 4096) * 111) % 1023) as u16)
        .collect();
    let input = g.metal.upload(&source)?;
    let routes = g.floats(34)?;
    let middle = g.floats(34 * 512 / 2)?;
    let output = g.floats(34 * 2048 / 2)?;
    for tail in [1, 2] {
        let tiles = g.metal.upload(&[256u32, 32, 0, 256, tail, 32])?;
        g.execute_paths(
            (32 + tail) as usize,
            &Paths::default(),
            Phase::Prefill,
            |p| {
                p.grid(
                    "qwen_gu_q4k",
                    (16, 2),
                    2,
                    &[
                        &input, &tiles, &routes, &gu.data, &gu.data, &gu.data, &gu.data, &middle,
                    ],
                    &params,
                );
                p.grid(
                    "qwen_down_q5k",
                    (32, 2),
                    2,
                    &[&middle, &tiles, &down.data, &down.data, &output],
                    &params,
                );
            },
        )?;
        for (buffer, width) in [(&middle, 512), (&output, 2048)] {
            let result = bf16s(buffer, 34 * width);
            assert!(result[..width].iter().any(|&x| x & 0x7fff != 0));
            let len = width * tail as usize;
            assert!(
                result[..len] == result[32 * width..32 * width + len],
                "tail {tail}, width {width}"
            );
        }
    }
    Ok(())
}

#[test]
fn joint_prompt_projection_matches_independent_padded_gemms() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let source: Vec<u16> = (0..128 * 2048)
        .map(|i| 0x3980 + (i * 91 % 1409) as u16)
        .collect();
    let x = g.metal.upload(&source)?;
    let weights = [
        q80(&g, 2048, 256, 77)?,
        q80(&g, 2048, 128, 105)?,
        q80(&g, 2048, 128, 91)?,
    ];
    let pair = || g.floats(128 * 256);
    let dest = [pair()?, pair()?, pair()?];
    let single = [pair()?, pair()?, pair()?];
    for (n, count) in [(1, 2), (33, 3), (64, 2), (127, 3)] {
        let outputs = weights
            .iter()
            .zip(dest.iter())
            .take(count)
            .collect::<Vec<_>>();
        g.execute_paths(n, &Paths::default(), Phase::Prefill, |p| {
            p.joint(&x, &outputs);
            for (w, y) in weights.iter().zip(&single).take(count) {
                p.mul(w, &x, y);
            }
        })?;
        for (i, w) in weights.iter().take(count).enumerate() {
            let size = n * w.rows as usize;
            let mut joint = vec![0.; size];
            let mut reference = vec![0.; size];
            get(&dest[i], 0, &mut joint);
            get(&single[i], 0, &mut reference);
            assert!(joint == reference, "rows {n}, output {i}");
        }
    }
    Ok(())
}

#[test]
fn tree_scores_use_the_completed_key_on_each_ancestor_path() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let value = |i: usize| ((i * 29 + i / 13 + i / 307) % 41) as i32 - 20;
    let bits = |i| ((value(i) as f32).to_bits() >> 16) as u16;
    let queries = g
        .metal
        .upload(&(0..8 * 512).map(bits).collect::<Vec<_>>())?;
    let kv = g
        .metal
        .upload(&(0..2072 * 1152).map(bits).collect::<Vec<_>>())?;
    // The two depth-one siblings may both finish the same logical block.
    // The last row can finish a second one without seeing its uncles.
    let parents = [0, 0, 0, 1, 2, 4, 5, 6];
    for (pos, n) in [(2050usize, 8usize), (2058, 5), (2063, 1)] {
        let paths = Paths::new(&parents[..n]);
        let stride = ((pos + n) / 4).next_multiple_of(32);
        let scores = g.floats(stride * n)?;
        g.execute_paths(n, &paths, Phase::Decode, |p| {
            p.grid(
                "qwen_tree_scores",
                ((pos / 4).div_ceil(32) + 1, 1),
                8,
                &[&queries, &kv, &scores],
                &[pos as u32, n as u32, stride as u32, (stride / 32) as u32],
            );
        })?;
        let mut actual = vec![0.; n * stride];
        get(&scores, 0, &mut actual);
        for r in 0..n {
            for b in 0..(pos + paths.depth(r) + 1) / 4 {
                let end = b * 4 + 3;
                let slot = if end < pos {
                    end
                } else {
                    let mut node = r;
                    while paths.depth(node) > end - pos {
                        node = parents[node];
                    }
                    pos + node
                };
                let mut total = 0;
                for h in 0..4 {
                    let dot: i32 = (0..128)
                        .map(|i| value(r * 512 + h * 128 + i) * value(slot * 1152 + 1024 + i))
                        .sum();
                    total += dot.max(0);
                }
                assert_eq!(
                    actual[r * stride + b],
                    total as f32,
                    "pos={pos} row={r} b={b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn tree_rank_matches_stable_top_blocks_at_boundaries_and_with_ties() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let w = Work::new(&g, crate::text::MAX_CONTEXT)?;
    let n = 8;
    let paths = Paths::new(&[0, 0, 0, 1, 2, 4, 5, 6]);
    for pos in [2_049usize, 32_761, 131_075, crate::text::MAX_CONTEXT - n] {
        let stride = ((pos + n) / 4).next_multiple_of(32);
        let params = [pos as u32, n as u32, stride as u32, (stride / 32) as u32];
        let mut data = vec![f32::MAX; n * stride];
        let mut expected = Vec::new();
        for r in 0..n {
            let blocks = (pos + paths.depth(r) + 1) / 4;
            let mut ids: Vec<_> = (0..blocks).collect();
            for &b in &ids {
                data[r * stride + b] = match r {
                    0 => 0.,
                    1 => (b * 353 % 29) as f32,
                    2 => f32::from_bits(1f32.to_bits() + (b * 41 % 7817) as u32),
                    3 => (b * 101 % 8209) as f32 / 51.,
                    4 => (b % 113) as f32,
                    5 => f32::from(b + 512 >= blocks),
                    6 => f32::from(b < 511),
                    _ => (b * 313 + b / 79) as f32,
                };
            }
            ids.sort_by_key(|&b| std::cmp::Reverse(data[r * stride + b].to_bits()));
            ids.truncate(512);
            ids.sort_unstable();
            expected.push((blocks, ids));
        }
        put(&w.scratch, 0, &data);
        put(&w.selected, 0, &vec![f32::MAX; n * 512]);
        g.execute_paths(n, &paths, Phase::Decode, |p| p.qwen_tree_rank(&w, &params))?;
        let mut actual = vec![0.; n * 512];
        get(&w.selected, 0, &mut actual);
        for (r, (blocks, ids)) in expected.iter().enumerate() {
            if *blocks > 512 {
                for (k, &b) in ids.iter().enumerate() {
                    assert_eq!(
                        actual[r * 512 + k].to_bits() as usize,
                        b,
                        "pos={pos} row={r} k={k}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn decode_attention_preserves_split_order_and_excludes_siblings() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let parents = [0, 0, 0, 1, 2, 4, 5, 6];
    // Zero Q/K gives every visible token a unit unnormalized weight.
    // The two heads, 8-channel loads and physical rows all carry tags.
    let tag =
        |slot: usize, head: usize, col: usize| ((slot * 17 + head * 7 + col / 8) % 31) as i32 - 15;
    for (pos, n) in [(30usize, 1usize), (97, 5), (2050, 8), (8191, 1)] {
        let paths = Paths::new(&parents[..n]);
        let splits = (pos + n).div_ceil(32).clamp(2, 16);
        let stride = n.next_multiple_of(4);
        let mut raw = vec![0u16; (pos + n) * 1152];
        for slot in 0..pos + n {
            for head in 0..2 {
                for col in 0..256 {
                    raw[slot * 1152 + 512 + head * 256 + col] =
                        ((tag(slot, head, col) as f32).to_bits() >> 16) as u16;
                }
            }
        }
        let mut indices = vec![0u32; n * 512];
        for r in 0..n {
            let complete = (pos + paths.depth(r) + 1) / 4;
            for i in 0..512 {
                indices[r * 512 + i] = (complete.saturating_sub(512) + i) as u32;
            }
        }
        let kv = g.metal.upload(&raw)?;
        let lists = g.metal.upload(&indices)?;
        let queries = g.metal.upload(&vec![0u16; stride * 4096])?;
        let parts = n * splits * 16;
        let output = g.floats(parts * 256)?;
        let stats = g.floats(parts * 2)?;
        g.execute_paths(n, &paths, Phase::Decode, |p| {
            p.qwen_attend(
                [&queries, &kv, &lists, &output, &stats],
                [pos as u32, n as u32, stride as u32, splits as u32],
            );
        })?;
        let mut sums = vec![0.; parts * 256];
        let mut stats_out = vec![0.; parts * 2];
        get(&output, 0, &mut sums);
        get(&stats, 0, &mut stats_out);
        for r in 0..n {
            let end = pos + paths.depth(r) + 1;
            let begin = (end / 4).saturating_sub(512) * 4;
            let share = (end - begin).div_ceil(4).div_ceil(16).next_multiple_of(8) * 4;
            let mut nodes = vec![r];
            while *nodes.last().unwrap() != 0 {
                nodes.push(parents[*nodes.last().unwrap()]);
            }
            nodes.reverse();
            for (split, first) in (begin..end).step_by(share).enumerate() {
                let last = (first + share).min(end);
                for head in 0..2 {
                    let base = ((r * 2 + head) * splits + split) * 8;
                    for part in base..base + 8 {
                        assert_eq!(stats_out[2 * part], 0.);
                        assert_eq!(stats_out[2 * part + 1], (last - first) as f32);
                        for col in (0..256).step_by(8) {
                            let expected: i32 = (first..last)
                                .map(|i| {
                                    let slot = if i < pos { i } else { pos + nodes[i - pos] };
                                    tag(slot, head, col)
                                })
                                .sum();
                            assert_eq!(
                                sums[part * 256 + col],
                                expected as f32,
                                "pos={pos} row={r} head={head} split={split} col={col}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn prompt_attention_covers_a_partial_four_row_group() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let n = 7;
    let start = 30;
    let stride = 8;
    let q = g.metal.upload(&vec![0u16; stride * 4096])?;
    let kv = g.metal.upload(&vec![0x3f80u16; (start + n) * 1152])?;
    let lists = g.floats(2 * 2112)?;
    let output = g.floats(stride * 16 * 256)?;
    let stats = g.floats(stride * 16 * 2)?;
    g.execute_paths(n, &Paths::default(), Phase::Prefill, |p| {
        p.qwen_attend(
            [&q, &kv, &lists, &output, &stats],
            [start as u32, n as u32, stride as u32, 1],
        );
    })?;
    let mut sums = vec![0.; stride * 16 * 256];
    let mut stat = vec![0.; stride * 16 * 2];
    get(&output, 0, &mut sums);
    get(&stats, 0, &mut stat);
    for row in 0..n {
        let count = (start + row + 1) as f32;
        for head in 0..2 {
            let base = (row / 4 * 2 + head) * 32 + row % 4 * 8;
            for j in base..base + 8 {
                assert_eq!(stat[j * 2 + 1], count);
                assert!(sums[j * 256..(j + 1) * 256].iter().all(|&v| v == count));
            }
        }
    }
    Ok(())
}
