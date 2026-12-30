// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/gguf_float.metal
// and runtime/metal/abi/Gguf.h. BQEngine changes: one dense segment per
// dispatch, contiguous rows and widened output for convolution and routing.
// See README.md and THIRD_PARTY_NOTICES.

#pragma clang fp reassociate(off)
#define GGUF_FLOAT_COLUMNS 8u
#define GGUF_FLOAT_ROWS 32u
#define GGUF_FLOAT_SPLITS 8u

struct GgufFloatParams {
  uint rows, input_size, columns, first;
};
template <typename W> struct FloatRows {
  static ulong bytes(uint K) { return ulong(K) * sizeof(W); }
};
template <typename W> inline device const uchar *float_row(device const uchar *weights, uint column, uint K) {
  return weights + ulong(column) * FloatRows<W>::bytes(K);
}

// A dispatch's column tiles are its projections' in projection order.
template <typename T> struct FloatProjection {
  device const uchar *weights;
  device T *output;
  uint output_size, out_stride, out_offset, tile;
};
namespace gguf_float {

constant constexpr uint kFragments = GGUF_FLOAT_ROWS / 8;   // 8-row fragments per threadgroup
constant constexpr uint kStep = 64;                         // inputs per step: eight runs of 8

// Eight consecutive values of a row from input k (a multiple of 8) as fp32; zeros past the row's last run.
template <typename W> struct Eight;
template <> struct Eight<bfloat> {
  uint4 pairs;
  static Eight load(device const uchar *row, uint k, bool inside) {
    return {inside ? *reinterpret_cast<device const uint4 *>(row + ulong(k) * 2) : uint4(0)};
  }
  float operator[](uint i) const { return float(as_type<bfloat2>(pairs[i / 2])[i % 2]); }
  Eight values() const { return *this; }
};
template <> struct Eight<float> {
  float4 low, high;
  static Eight load(device const uchar *row, uint k, bool inside) {
    device const float4 *quads = reinterpret_cast<device const float4 *>(row + ulong(k) * 4);
    return inside ? Eight{quads[0], quads[1]} : Eight{float4(0), float4(0)};
  }
  float operator[](uint i) const { return i < 4 ? low[i] : high[i - 4]; }
  Eight values() const { return *this; }
};
// Output columns [8 tile, 8 tile + 8) of rows [32 y, 32 y + 32). Simdgroup s takes part s of the K steps, then
// simdgroup f adds fragment f's parts in order, so a result depends neither on the grid nor on the row count.
template <typename W, typename T, uint Fragments = kFragments, uint Splits = GGUF_FLOAT_SPLITS>
inline void project(device const bfloat *input, FloatProjection<T> projection, constant GgufFloatParams &p, uint y,
                    uint sg, uint lane, threadgroup float2 *parts) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint K = p.input_size, runs = K / 8, column = projection.tile * GGUF_FLOAT_COLUMNS + l.fn,
             row0 = y * (8 * Fragments);
  const uint live = min(8 * Fragments, p.rows - row0);
  const uint steps = (K + kStep - 1) / kStep, first = sg * steps / Splits, last = (sg + 1) * steps / Splits;
  device const uchar *w0 = float_row<W>(projection.weights, column, K),
                     *w1 = float_row<W>(projection.weights, column + 1, K);
  const auto load = [&](uint step, thread Eight<W> (&b)[2]) {
    const uint run = step * 8 + l.fm;
    b[0] = Eight<W>::load(w0, run * 8, run < runs);
    b[1] = Eight<W>::load(w1, run * 8, run < runs);
  };
  float2 acc[Fragments][2];
#pragma unroll
  for (uint f = 0; f < Fragments; ++f) acc[f][0] = acc[f][1] = float2(0);
  Eight<W> next[2];
  load(first, next);
  for (uint step = first; step < last; ++step) {
    const auto b0 = next[0].values(), b1 = next[1].values();
    if (step + 1 < last) load(step + 1, next);
    const uint run = step * 8 + l.fn;
    // `continue`, not `break`: after a loop exit the compiler cannot prove uniform, the last fragment's sums came out
    // wrong under shader validation.
#pragma unroll
    for (uint f = 0; f < Fragments; ++f) {
      if (f * 8 >= live) continue;
      const uint row = f * 8 + l.fm;
      device const uchar *x = reinterpret_cast<device const uchar *>(input + ulong(row0 + row) * K);
      const Eight<bfloat> a0 = Eight<bfloat>::load(x, run * 8, row < live && run < runs);
      const Eight<bfloat> a1 = Eight<bfloat>::load(x, run * 8 + 8, row < live && run + 1 < runs);
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<float>(acc[f][j % 2], float2(a0[j], a1[j]), float2(b0[j], b1[j]));
    }
  }
#pragma unroll
  for (uint f = 0; f < Fragments; ++f) parts[(sg * Fragments + f) * 32 + lane] = acc[f][0] + acc[f][1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint f = sg, row = f * 8 + l.fm;
  if (f >= Fragments || row >= live) return;
  float2 total = float2(0);
  for (uint s = 0; s < Splits; ++s) total += parts[(s * Fragments + f) * 32 + lane];
  device T *out = projection.output + ulong(row0 + row) * projection.out_stride + projection.out_offset + column;
  if (p.columns != kRouterWidth) total = float2(bfloat2(total));
  out[0] = T(total.x);
  out[1] = T(total.y);
}

} // namespace gguf_float

static_assert(GGUF_FLOAT_SPLITS >= gguf_float::kFragments, "simdgroup f reduces fragment f");


#define INK_FLOAT(Name, W) \
kernel void Name(device const bfloat *input [[buffer(0)]], device const uchar *w [[buffer(1)]], \
                 device float *out [[buffer(2)]], constant GgufFloatParams &p [[buffer(15)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float2 parts[GGUF_FLOAT_SPLITS * gguf_float::kFragments * 32]; \
  const FloatProjection<float> f = {w, out, p.columns, p.columns, 0, tg.x}; \
  gguf_float::project<W, float>(input + p.first * p.input_size, f, p, tg.y, sg, lane, parts); \
}
INK_FLOAT(ink_float_bf16, bfloat)
INK_FLOAT(ink_float_f32, float)
