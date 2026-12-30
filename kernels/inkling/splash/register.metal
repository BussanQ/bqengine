// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/common/gguf_sgmatrix.h and kernels/decode/linear_gguf_sgmatrix.metal.
// BQEngine changes: FP32 logits, widened BF16 projections and one lane with bounded live rows. See README.md and THIRD_PARTY_NOTICES.

using namespace metal;

// The eight-row X^T table of the Apple9 GGUF register kernel (LinearInput::Table16, laid out in metal/abi/Gguf.h):
// a 64-input span's values in xt_offset order, and row-minor sums of every 32 inputs and seeds of every 16.
// The two targets share this implementation and differ in hidden size
// and in the format of the unrounded vocabulary logits.
#ifdef BQ_QWEN_TILES
constant constexpr uint kJointWidth = 2048, kLogitFormat = GGUF_FMT_Q6K, kRouterWidth = 256;
#else
constant constexpr uint kJointWidth = 2304, kLogitFormat = GGUF_FMT_IQ4XS, kRouterWidth = 128;
#endif
// The PLE gate consumes native BF16 planes. Other consumers keep
// FP32 slots so they can share buffers with the ordinary GGUF path.
// The matrix prefill epilogue always rounds. Only the register kernel
// returns unrounded vocabulary logits.
template<class F, bool Decode>
inline void projection_store(device float *out, ulong at, float v) {
  if (F::Id == GGUF_FMT_BF16) ((device bfloat *)out)[at] = bfloat(v);
  else out[at] = Decode && F::Id == kLogitFormat ? v : float(bfloat(v));
}
namespace gguf_sg {

// Zero-point formats enter the MMA as 160 + code - zero, exact in bf16, so their chains start from -160 times the
// sum of their inputs.
constant constexpr uint kZeroPointOffset = 160;

constant constexpr uint kRows = GGUF_TABLE16_ROWS;
static_assert(GGUF_TABLE16_SPAN_VALUES == GGUF_TABLE16_SPAN_INPUTS * kRows, "a span holds every row's inputs");

// offset(j, k', m) = (((j >> 2) 8 + k') 4 + (m >> 1)) 8 + (j & 3) 2 + (m & 1)
inline uint xt_offset(uint j, uint kp, uint m) {
  return (((j >> 2) * 8 + kp) * 4 + (m >> 1)) * 8 + (j & 3) * 2 + (m & 1);
}

// Physical k inside a span -> (fragment j, row k').
inline uint2 klogical(uint k) {
  const uint q = k >> 5, h = (k >> 4) & 1, a = (k >> 2) & 3, b = (k >> 1) & 1, e = k & 1;
  return uint2(4 * q + 2 * h + b, 2 * a + e);
}

// One simdgroup writes one span of one row; the lane holds elements 2 lane, 2 lane + 1.
inline void write_input(device bfloat *table, device float *sums, uint width, uint span,
                        uint row, uint lane, bfloat a, bfloat b) {
  const uint2 l = klogical(2 * lane);
  table[span * GGUF_TABLE16_SPAN_VALUES + xt_offset(l.x, l.y, row)] = a;
  table[span * GGUF_TABLE16_SPAN_VALUES + xt_offset(l.x, l.y + 1, row)] = b;
  float s = float(a) + float(b);
  s += simd_shuffle_xor(s, 1u);
  s += simd_shuffle_xor(s, 2u);
  s += simd_shuffle_xor(s, 4u);
  if ((lane & 7) == 0) sums[(span * (GGUF_TABLE16_SPAN_SEEDS / kRows) + lane / 8) * kRows + row] = -float(kZeroPointOffset) * s;
  const float s32 = s + simd_shuffle_xor(s, 8u);
  if ((lane & 15) == 0) sums[table16_sums32_offset(width) + (span * (GGUF_TABLE16_SPAN_SUMS / kRows) + lane / 16) * kRows + row] = s32;
}

struct Table16 {
  static ulong sums_per_tile(uint width) { return table16_sums_per_tile(width); }
  static void write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                    uint lane, bfloat a, bfloat b) {
    write_input(table, sums, width, span, row, lane, a, b);
  }
};

} // namespace gguf_sg

namespace gguf_sg {

template <class F> struct Shape {
  enum : uint {
    Linear = F::Kind == QuantLinear,
    HasMin = Linear && F::Zero == 0,                          // Q4_K, Q5_K, Q4_1, Q5_1, Q2_K, MLX affine: s code + m
    // Linear codes past 127 (MLX affine 8-bit), which enter the MMA as the code itself: no bf16 128 + code holds them
    Wide = QuantWideCodes<F>::value,
    // Chains that start from -160 times the sum of their inputs, so that 160 + code - zero enters the MMA as an exact
    // bf16; also Q2_K's min per 16 inputs.
    Seeded = Linear && (!HasMin || F::Group == 16),
    // bf16 bits of the operand of code 0: 128, or 160 - zero when seeded
    Operand = 0x4300 + (Seeded ? kZeroPointOffset - 128 - F::Zero : 0),
    CG = F::Group == 16 ? 2 : 1,                              // MMA chains per 32 inputs
    CPG = CG * F::Group / 32,                                 // chains per coefficient group
    MinChains = CPG < 2 * CG ? CPG : 2 * CG,                  // chains per term: the group's, at most a span's
    // Spans decoded per coefficient unit: eight groups' worth, or half where the coefficients take twice the storage.
    UnitSpans = F::MetaGroups == 1 ? 1 : CG * (HasMin ? 2 : 1) <= 2 ? 4 : 2,
    J = 2 * UnitSpans * CG / CPG,                             // coefficients per column and unit
  };
  // A coefficient reads its own group's meta unit, so meta units of two or four groups split a coefficient unit: such
  // a format takes only rows of whole 256 inputs here.
  static_assert(F::MetaGroups == 8 || F::MetaGroups == 4 || F::MetaGroups == 2 || F::MetaGroups == 1,
                "a meta unit is one, two, four or eight groups");
  static_assert(UnitSpans * GGUF_TABLE16_SPAN_INPUTS == quant_register_unit(F::Id),
                "the host splits K in the coefficient units of quant_register_unit");
  static_assert(!Wide || (HasMin && !Seeded), "wide codes have a min per group");
  static_assert(F::Group == 16 || (F::Group % 32 == 0 && F::Group <= 32 * F::MetaGroups),
                "a coefficient covers 16 inputs, or whole groups of one meta unit");
  static_assert(CPG >= 1 && 2 * UnitSpans * CG % CPG == 0, "a coefficient unit holds whole coefficient groups");
  // decode reads only the current span's input sums, so the chains of a min or zero-point term must lie in one span.
  static_assert(!(HasMin && !Seeded) || CG == 1, "a min term's chains are 32-input groups");
  static_assert(2 * CG % MinChains == 0, "a min term's chains lie in one span");
};
template <class F> using Coef = metal::conditional_t<Shape<F>::HasMin != 0, float2, float>;
// Coefficients per threadgroup and unit; the kernels that take their format at run time hold the largest set.
template <class F> constant constexpr uint kCoefs = GGUF_TILE_COLUMNS * Shape<F>::J;
static_assert(GGUF_REGISTER_COLUMNS == 2 * 8, "a simdgroup's columns are its two 8-column MMA fragments");
constant constexpr uint kCoefFloat2s = kCoefs<FmtQ4K>;
// The exact bf16 operand of pair f of a chunk.
template <class F>
inline bfloat2 operand(typename F::Chunk ch, uint f, threadgroup const bfloat2 *lut) {
  typedef Shape<F> S;
  if constexpr (F::Kind == QuantLinear && S::Wide) {
    const uint pair = F::codes(ch)[f];
    return bfloat2(float2(pair & 0xFFFFu, pair >> 16));   // exact: bf16 holds every integer to 256
  } else if constexpr (F::Kind == QuantLinear) {
    return as_type<bfloat2>(F::codes(ch)[f] + S::Operand * 0x00010001u);   // Operand in both halves
  } else if constexpr (F::Kind == QuantCodebook) {
    return lut[(F::indices(ch) >> (8 * f)) & 0xFFu];
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 v = F::values(ch);
    return bfloat2(float2(as_type<char2>(ushort((f < 2 ? v.x : v.y) >> (16 * (f & 1))))));
  } else if constexpr (F::Kind == QuantFloat8) {   // exact: an E4M3 value has four significant bits
    const uint2 v = F::values(ch);
    const uint pair = ((f < 2 ? v.x : v.y) >> (16 * (f & 1))) & 0xFFFFu;
    return bfloat2(float2(quant_e4m3_pair(quant_byte_pairs(pair).x)));
  } else if constexpr (F::Kind == QuantFloat16) {   // the bf16 values themselves (quant_register_format)
    static_assert(is_same_v<typename F::Value, bfloat>, "the register tile takes bf16 values only");
    return as_type<bfloat2>(F::values(ch)[f]);
  } else {
    // Bytes, half the load of halves, as the magnitudes convert to bf16 from either.
    const uint2 w = F::words(ch);
    const uchar4 m = as_type<uchar4>(F::bytes(f < 2 ? w.x : w.y));
    const float2 v = float2(f & 1 ? m.zw : m.xy);
    return bfloat2(select(v, -v, F::negated(ch, f)));
  }
}

// What a coefficient is decoded from: its meta unit and, with ScaleInChunk, chunk 0 of its first group.
template <class F> struct CoefSource {
  typename F::Meta meta;
  typename F::Chunk chunk;
};
template <class F>
inline CoefSource<F> coefficient_source(device uchar *w0, device uchar *w1, device uchar *meta, uint plane_tile,
                                        uint groups, uint column, uint u, uint j) {
  typedef Shape<F> S;
  const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG;   // its first chain's 32-input group
  const uint units = groups / F::MetaGroups;
  CoefSource<F> src;
  src.meta = F::loadMeta(meta + ((ulong(plane_tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + column) * F::MetaBytes);
  if constexpr (F::ScaleInChunk) {
    const ulong at = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + column;
    src.chunk = F::loadChunk(w0 + at * F::P0, w1 + at * F::P1, 0);
  }
  return src;
}
// The scale s; with a min, (s, m - 128 s), or (s, m) for wide codes, or (s, m / -160) for a seeded min, whose product
// with the seed is m times the sum of the inputs.
template <class F> inline Coef<F> coefficient(CoefSource<F> src, uint u, uint j) {
  typedef Shape<F> S;
  const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG, h = j * S::CPG % S::CG;
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(src.meta, src.chunk);
  else k = F::coef(src.meta, ushort(g % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  if constexpr (S::HasMin && S::Seeded) return float2(s, m * (-1.0f / kZeroPointOffset));
  else if constexpr (S::HasMin && S::Wide) return float2(s, m);
  else if constexpr (S::HasMin) return float2(s, fma(-128.0f, s, m));
  else return s;
}

// A threadgroup decodes GGUF_TILE_COLUMNS columns of one segment and K partition tg.y for L request lanes of eight
// rows, into bf16 rows or, for the epilogue GGUF_DECODE_FLOAT32, fp32 ones.
template <class F, uint L>
inline void decode(device const bfloat *table, device const float *sums, device uchar *w0,
                   device uchar *w1, device uchar *meta, device float *out,
                   device coherent(device) float *partials, device atomic_uint *counters,
                   const GgufDecodeParams p, uint2 tg, uint tid, uint sg,
                   uint lane, threadgroup const bfloat2 *lut, threadgroup Coef<F> *coefs,
                   threadgroup uint *arrival) {
  typedef Shape<F> S;
  typedef Coef<F> C;
  constexpr uint FG = 4 / S::CG;  // fragments per chain
  const uint K = p.input_size, spans = K / GGUF_TABLE16_SPAN_INPUTS, groups = K / 32, splits = p.splits;
  const uint units = spans / S::UnitSpans;
  const uint u0 = tg.y * units / splits, u1 = (tg.y + 1) * units / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn, c = fn / 2;
  const uint base = tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS, plane_tile = base / QUANT_TILE_ROWS,
             plane_row = base % QUANT_TILE_ROWS;
  constexpr uint NC = GGUF_REGISTER_COLUMNS;
  threadgroup C *cu = coefs + sg * NC * S::J;

  // Read through 32-bit indices of whole payloads, which the load itself scales: 64-bit addresses would cost
  // registers. A segment holds far fewer than 2^32 payloads.
  struct Plane0 { uchar b[F::P0]; };
  struct Plane1 { uchar b[F::P1 ? F::P1 : 1]; };
  device Plane0 *g0 = reinterpret_cast<device Plane0 *>(w0);
  device Plane1 *g1 = reinterpret_cast<device Plane1 *>(w1);
  uint span = u0 * S::UnitSpans;
  uint at = (plane_tile * groups + 2 * span) * QUANT_TILE_ROWS + plane_row + fm;
  typename F::Chunk cur[2][2], nxt[2][2];
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      ch[nf][0] = F::loadChunk(g0[at + nf * 8].b, g1[at + nf * 8].b, c);
      ch[nf][1] = F::loadChunk(g0[at + nf * 8 + QUANT_TILE_ROWS].b, g1[at + nf * 8 + QUANT_TILE_ROWS].b, c);
    }
  };
  // Eight rows' inputs of one K per vector; two rows' seeds or 32-input sums per pair.
  device const vec<bfloat, 8> *xt = reinterpret_cast<device const vec<bfloat, 8> *>(table);
  device const float2 *pairs = reinterpret_cast<device const float2 *>(sums);
  const uint tilePairs = uint(table16_sums_per_tile(K)) / 2, sums32 = uint(table16_sums32_offset(K)) / 2;

  float2 acc[L][2];
#pragma unroll
  for (uint r = 0; r < L; ++r) acc[r][0] = acc[r][1] = float2(0);
  load(cur);
  for (uint u = u0; u < u1; ++u) {
    // Each coefficient is decoded once, and every source load is issued before the first decode waits for one.
    constexpr uint I = (NC * S::J + 31) / 32;
    CoefSource<F> src[I];
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J) src[i] = coefficient_source<F>(w0, w1, meta, plane_tile, groups, plane_row + e % NC, u, e / NC);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J) cu[e] = coefficient<F>(src[i], u, e / NC);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint us = 0; us < S::UnitSpans; ++us) {
      const bool more = us + 1 < S::UnitSpans || u + 1 < u1;
      at += 2 * QUANT_TILE_ROWS;
      if (more) load(nxt);
#pragma unroll
      for (uint q = 0; q < 2; ++q) {
        bfloat2 a[2][4];
        C cs[S::CG][2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
          for (uint f = 0; f < 4; ++f) a[nf][f] = operand<F>(cur[nf][q], f, lut);
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];
        }
        // Whether this 32-input group of the table closes a term's inputs, a coefficient group or its span.
        const bool closes = ((us * 2 + q) * S::CG + S::CG) % S::MinChains == 0;
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          const vec<bfloat, 8> bq = xt[span * (GGUF_TABLE16_SPAN_VALUES / 8) + (r * K + (8 * q + fm) * 4 + c)];
          float2 sum = float2(0), seed[S::CG];
          if ((S::HasMin || S::Seeded) && S::CG == 1 && closes) {
            // The sum of the term's inputs: this 32-input sum and, closing a term of 64 inputs, the span's other.
            sum = pairs[span * (GGUF_TABLE16_SPAN_SUMS / 2) + (sums32 + r * tilePairs + q * 4 + c)];
#pragma unroll
            for (uint t = 1; t < S::MinChains; ++t) {
              const int earlier = int(q) - int(t);   // an earlier 32-input group of the span
              sum += pairs[span * (GGUF_TABLE16_SPAN_SUMS / 2) + (sums32 + r * tilePairs + c + earlier * 4)];
            }
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h)   // a 16-input chain's seed from the table, a term's once from its sum
            seed[h] = !S::Seeded ? float2(0)
                      : S::CG == 2 ? pairs[span * (GGUF_TABLE16_SPAN_SEEDS / 2) + (r * tilePairs + (2 * q + h) * 4 + c)]
                                   : -float(kZeroPointOffset) * sum;
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) {
#pragma unroll
            for (uint nf = 0; nf < 2; ++nf) {
              float2 dot = seed[h];
              // Counted from 0: with function constants the compiler leaves a loop whose bounds depend on an outer
              // loop's variable rolled, with its fragments in thread memory.
#pragma unroll
              for (uint f = 0; f < FG; ++f)
                sgmatrix::mma_acc<bfloat>(dot, a[nf][h * FG + f],
                                          reinterpret_cast<thread const bfloat2 *>(&bq)[h * FG + f]);
              if constexpr (S::HasMin) {
                acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                if (S::Seeded || closes) acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
              } else {
                acc[r][nf] = fma(dot, float(cs[h][nf]), acc[r][nf]);
              }
            }
          }
        }
      }
      ++span;
      if (more) {
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) cur[nf][0] = nxt[nf][0], cur[nf][1] = nxt[nf][1];
      }
    }
  }
  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float v) {
    if (row < p.live) projection_store<F,true>(out, ulong(row) * stride + column0 + column, v);
  };
  // Partials [lane][split][8 rows][columns], a counter per tile of destination columns: segments never share one.
  const auto partial = [&](uint s, uint row, uint column) {
    return partials + ((ulong(row / 8) * splits + s) * 8 + row % 8) * stride + column0 + column;
  };
  const auto each = [&](auto take) __attribute__((always_inline)) {
#pragma unroll
    for (uint r = 0; r < L; ++r)
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
        for (uint i = 0; i < 2; ++i) take(r * 8 + fn + i, sg * GGUF_REGISTER_COLUMNS + nf * 8 + fm, acc[r][nf][i]);
  };
  if (splits == 1) {
    each(store);
    return;
  }
  each([&](uint row, uint column, float v) { *partial(tg.y, row, column) = v; });
  device atomic_uint *counter = counters + column0 / GGUF_TILE_COLUMNS;
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  split_add<GGUF_TILE_COLUMNS, L * 8, GGUF_REGISTER_THREADS>(
      splits, L * 8, tid, [&](uint s, uint row, uint column, uint) { return partial(s, row, column); }, store);
  split_release(counter, tid);
}

} // namespace gguf_sg

// The last row is repeated to form a full tile. Its extra outputs are
// suppressed in the epilogue, including for a draft that skips the anchor.
kernel void ink_prepare(device const bfloat *in [[buffer(0)]],device bfloat *table [[buffer(1)]],
                        device float *sums [[buffer(2)]],constant uint *p [[buffer(15)]],
                        uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  const uint width=p[0],span=tid/256,row=(tid/32)%8;
  const uint offset=(p[1]+min(row,p[2]-1))*width+span*64+2*lane;
  gguf_sg::write_input(table,sums,width,span,row,lane,in[offset],in[offset+1]);
}

#define INK_REGISTER(F, SUFFIX) \
kernel void ink_sg_##SUFFIX(device uchar *w [[buffer(0)]], device const bfloat *table [[buffer(1)]], \
  device const float *sums [[buffer(2)]], device float *out [[buffer(3)]], \
  device coherent(device) float *partials [[buffer(4)]], device atomic_uint *counters [[buffer(5)]], \
  constant uint *p [[buffer(15)]], uint2 tg [[threadgroup_position_in_grid]], \
  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bfloat2 lut[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1]; \
  threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>]; \
  threadgroup uint arrival; \
  quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS); \
  gguf_sg::decode<F,1>(table,sums,w,w+p[5],w+p[6],out,partials,counters, \
                         GgufDecodeParams{p[0],p[1],p[2],p[3],p[4]},tg,tid,sg,lane,lut,coefs,&arrival); \
}

// Prefill scheduling and tiles from shared/gguf_linear.metal,
// common/row_walk.h and abi/Gguf.h, with a guarded FP32 store.
#define GGUF_PREFILL_GROUP_ROWS 48u
#define GGUF_PREFILL_SHORT_ROWS 32u
// The (column tile, row group) of threadgroup x: a column tile's groups, or each `block` of them, lie side by side, so
// that its weights stream from DRAM once for all of them.
inline uint2 row_group_walk(uint x, uint width, uint groups, uint block) {
  if (block == 0 || block >= groups) return uint2(x / groups, x % groups);
  const uint each = width / groups * block, b = x / each, rest = x % each, across = min(block, groups - b * block);
  return uint2(rest / across, b * block + rest % across);
}

// Prefill tile: row groups of any plan, unsplit over K. store(row, column, sum) counts rows from the group's first and
// columns from the tile's.
template <class F, ushort Rows, class Store>
inline void gguf_prefill_rows(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                              uint input_size, uint origin, threadgroup half *stage, threadgroup half2 *tl,
                              uint simd_lane, uint simd_group, Store store) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS;
  static_assert(Rows * Cols * sizeof(float) <= kStagedStages * sizeof(half), "the stages hold a simdgroup's sums");
  const uint column0 = simd_group * Cols;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, Cols, GGUF_STAGED_STEP>(input, input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, Rows, Cols, GGUF_STAGED_STEP>(input, w0, w1, meta, input_size, origin + column0, my, tl, simd_lane, 0,
                                                     input_size / GGUF_STAGED_STEP, 0, acc);
  // The simdgroups take turns on all of the stages: with each lane storing sums from its own registers, shader
  // validation loses some of them. Read each sum at one place only, or it moves to slow thread memory.
  threadgroup float *sums = reinterpret_cast<threadgroup float *>(stage);
  for (uint turn = 0; turn < GGUF_TILE_COLUMNS / Cols; ++turn) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (turn != simd_group) continue;
    gguf_elements(acc, [&](uint row, uint column, float v) { sums[row * Cols + column] = v; });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = simd_lane; row < Rows; row += 32)
#pragma unroll
      for (ushort column = 0; column < Cols; ++column) store(row, column0 + column, sums[row * Cols + column]);
  }
}
// `origin` is the tile's first column in the planes. The two loops differ only in the rows their matmuls hold.
template <class F, class Store>
inline void gguf_prefill_group(bool whole, device bfloat *input, device uchar *w0, device uchar *w1,
                               device uchar *meta, uint input_size, uint origin, threadgroup half *stage,
                               threadgroup half2 *tl, uint simd_lane, uint simd_group, Store store) {
  if (whole)
    gguf_prefill_rows<F, GGUF_PREFILL_GROUP_ROWS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane,
                                                  simd_group, store);
  else
    gguf_prefill_rows<F, GGUF_PREFILL_SHORT_ROWS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane,
                                                  simd_group, store);
}

#define INK_PREFILL(F, SUFFIX) \
kernel void ink_matrix_##SUFFIX(device uchar *w [[buffer(0)]], device bfloat *x [[buffer(1)]], \
  device float *out [[buffer(2)]], constant uint *p [[buffer(15)]], \
  uint group [[threadgroup_position_in_grid]], uint size [[threadgroups_per_grid]], \
  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint tid [[thread_index_in_threadgroup]]) { \
  alignas(float) threadgroup half scratch[kStagedStages]; \
  threadgroup half2 lut[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1]; \
  quant_pair_table<F>(lut,tid,GGUF_STAGED_THREADS); \
  const uint whole=p[1], groups=size/(p[2]/64); \
  const uint2 at=row_group_walk(group,size,groups,2); \
  const uint col=at.x*64,row=min(whole,at.y)*48+(at.y-min(whole,at.y))*32; \
  x+=(p[3]+row)*p[0]; \
  gguf_prefill_group<F>(at.y<whole,x,w,w+p[5],w+p[6],p[0],col,scratch,lut,lane,sg, \
    [&](uint i,uint j,float v){if(row+i<p[4])projection_store<F,false>(out,(row+i)*p[2]+col+j,v);}); \
}

#define INK_PROJECTION(F,S) INK_REGISTER(F,S) INK_PREFILL(F,S)
#ifdef BQ_QWEN_TILES
INK_PROJECTION(FmtBF16, bf16)
#endif
INK_PROJECTION(FmtQ80, q80)
INK_PROJECTION(FmtQ4K, q4k)
INK_PROJECTION(FmtQ5K, q5k)
INK_PROJECTION(FmtQ6K, q6k)
INK_PROJECTION(FmtIQ3XXS, iq3xxs)
INK_PROJECTION(FmtAF4G64, af4g64)
INK_PROJECTION(FmtIQ4XS, iq4xs)

// A common X table feeds up to three independently quantized projections.
// Keep each output's existing row stride. Its K partials and counters occupy
// a disjoint range of the shared scratch (offset in output channels).
template<class A, class B, class C>
inline void ink_join(device const bfloat *table,device const float *sums,
                     device uchar *a,device uchar *b,device uchar *c,
                     device float *ya,device float *yb,device float *yc,
                     device coherent(device) float *partials,device atomic_uint *counters,
                     constant uint *p,uint2 group,uint tid,uint sg,uint lane,
                     threadgroup float2 *coefs,threadgroup uint *arrival) {
  uint segment=group.x>=p[2]/64;
  if (group.x >= (p[2]+p[6])/64) segment=2;
  const uint offset=segment==0?0:segment==1?p[2]:p[2]+p[6];
  device uchar *w=segment==0?a:segment==1?b:c;
  device float *y=segment==0?ya:segment==1?yb:yc;
  constant uint *desc=p+2+4*segment;
  const auto run=[&](auto fmt) __attribute__((always_inline)){
    using F=decltype(fmt);
    gguf_sg::decode<F,1>(table,sums,w,w+desc[1],w+desc[2],y,partials+offset*8*p[0],counters+offset/64,
                         GgufDecodeParams{kJointWidth,p[0],desc[0],0,p[1]},uint2(group.x-offset/64,group.y),
                         tid,sg,lane,nullptr,reinterpret_cast<threadgroup gguf_sg::Coef<F> *>(coefs),arrival);
  };
  if(desc[3]==A::Id)run(A());
  else if(desc[3]==B::Id)run(B());
  else run(C());
}
#define INK_JOIN(A,B,C,S) \
kernel void ink_join_##S(device const bfloat *table [[buffer(0)]],device const float *sums [[buffer(1)]], \
  device uchar *a [[buffer(2)]],device uchar *b [[buffer(3)]],device uchar *c [[buffer(4)]], \
  device float *ya [[buffer(5)]],device float *yb [[buffer(6)]],device float *yc [[buffer(7)]], \
  device coherent(device) float *partials [[buffer(8)]],device atomic_uint *counters [[buffer(9)]], \
  constant uint *p [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
    threadgroup float2 coefs[gguf_sg::kCoefFloat2s]; \
    threadgroup uint arrival; \
    ink_join<A,B,C>(table,sums,a,b,c,ya,yb,yc,partials,counters,p,group,tid,sg,lane,coefs,&arrival); \
}
INK_JOIN(FmtQ80,FmtQ80,FmtQ80,q80)
INK_JOIN(FmtQ80,FmtQ6K,FmtQ5K,q856)
INK_JOIN(FmtQ4K,FmtQ5K,FmtQ6K,q456)
INK_JOIN(FmtQ4K,FmtQ5K,FmtIQ3XXS,iq345)
INK_JOIN(FmtAF4G64,FmtAF4G64,FmtAF4G64,af4g64)
