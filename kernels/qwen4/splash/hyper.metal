// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/hyper_connection.metal
// and common/{activation,hyper_streams}.h. BQEngine specializes one lane,
// four FP32 streams, separate residual inputs and 2048 features per stream.
// See README.md and THIRD_PARTY_NOTICES.
inline float qwen_silu(float x) {
  return x / (1.f + fast::exp2(-1.44269504089f * x));
}
inline float qwen_sigmoid(float x) {
  return 1.f / (1.f + fast::exp2(-1.44269504089f * x));
}

// Signed Q8_0 has neither a zero-point nor an additive minimum. The
// register kernel consumes only the transposed values; it skips the sums.
static_assert(!gguf_sg::Shape<FmtQ80>::Seeded && !gguf_sg::Shape<FmtQ80>::HasMin,
              "Q8 table must not require input sums");
inline void qwen_table(device bfloat *table, uint at, uint row, bfloat value) {
  const uint2 k = gguf_sg::klogical(at % 64);
  table[at / 64 * GGUF_TABLE16_SPAN_VALUES + gguf_sg::xt_offset(k.x, k.y, row)] = value;
}

// Low-rank nonlinearities produce the up projection's register table.
kernel void qwen_hc_low(device const float *low [[buffer(0)]], device bfloat *table [[buffer(1)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  qwen_table(table, tid, row, bfloat(qwen_silu(low[row * 256 + tid] * .25f)));
}

kernel void qwen_hc_mix(device const bfloat *norm [[buffer(0)]], device const float *gate [[buffer(1)]],
                        device bfloat *mixed [[buffer(2)]], device bfloat *table [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.y, col = group.x * 256 + tid;
  float sum = 0;
  for (uint s = 0; s < 4; ++s) {
    const uint index = (row * 4 + s) * 2048 + col;
    sum += float(norm[index]) * qwen_sigmoid(gate[index]);
  }
  const bfloat x = bfloat(sum * .25f);
  mixed[row * 2048 + col] = x;
  qwen_table(table, col, row, x);
}

// The last four rows of down_inject operate on the unrounded normalized
// streams. Only the low-rank projection consumes the rounded BF16 input.
kernel void qwen_hc_loaded(device float4 *streams [[buffer(0)]], device const float4 *norm [[buffer(1)]],
                           device const float4 *inject [[buffer(2)]], device bfloat4 *normalized [[buffer(3)]],
                           device float *weights [[buffer(4)]], device const float4 *branch [[buffer(5)]],
                           constant uint *p [[buffer(15)]], uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sums[16];
  threadgroup float4 dots[16];
  const uint stream = sg / 4, first = sg * 32 + lane, base = row * 2048;
  const float previous = p[1] ? weights[row * 4 + stream] : 0.f;
  float4 x[4];
  float sum = 0;
  for (uint i = 0; i < 4; ++i) {
    const uint at = first + 128 * i;
    // Four runs of 128 values per SIMD group, interleaved across the four groups of the stream.
    const uint slot = at + stream * (512 - 128);
    x[i] = streams[base + slot];
    if (p[1]) {
      x[i] = fma(branch[row * 512 + slot % 512], float4(previous), x[i]);
      streams[base + slot] = x[i];
    }
    sum += dot(x[i], x[i]);
    x[i] *= norm[slot];
  }
  float4 part = 0;
  if (p[0])
    for (uint j = 0; j < 4; ++j)
      for (uint i = 0; i < 4; ++i)
        part[j] += dot(inject[j * 2048 + first + stream * 384 + 128 * i], x[i]);
  sum = simd_sum(sum);
  part = simd_sum(part);
  if (!lane) {
    sums[sg] = sum;
    dots[sg] = part;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto scale = [&](uint s) {
    float total = 0;
    for (uint g = 0; g < 4; ++g)
      total += sums[s * 4 + g];
    return rsqrt(total / 2048.f + 1.e-6f);
  };
  const float own = scale(stream);
  for (uint i = 0; i < 4; ++i)
    normalized[base + first + stream * 384 + 128 * i] = bfloat4(x[i] * own);
  if (!p[0] || sg || lane >= 4)
    return;
  float total = 0;
  for (uint s = 0; s < 4; ++s) {
    float d = 0;
    for (uint g = 0; g < 4; ++g)
      d += dots[s * 4 + g][lane];
    total += scale(s) * d;
  }
  weights[row * 4 + lane] = 2.f * qwen_sigmoid(total * .25f);
}

// One stream per group during decode. The last of the four groups
// to arrive reduces the injection weights, in stream order.
kernel void qwen_hc_stream(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                           device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
                           device float *weights [[buffer(4)]],
                           device coherent(device) float *partials [[buffer(5)]],
                           device atomic_uint *counters [[buffer(6)]], device bfloat *table [[buffer(7)]],
                           device const float *branch [[buffer(8)]], constant uint *p [[buffer(15)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
  threadgroup float scratch[32];
  threadgroup uint arrival;
  const uint first = group.x * 2048 + tid, base = group.y * 8192;
  const float previous = p[1] ? weights[group.y * 4 + group.x] : 0.f;
  float x[8], sum = 0.f;
  for (uint i = 0; i < 8; ++i) {
    const uint at = base + first + i * 256;
    x[i] = streams[at];
    if (p[1]) {
      x[i] = fma(branch[group.y * 2048 + tid + i * 256], previous, x[i]);
      streams[at] = x[i];
    }
    sum += x[i] * x[i];
  }
  sum = simd_sum(sum);
  if (!lane)
    scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint g = 0; g < 8; ++g)
    total += scratch[g];
  const float scale = rsqrt(total / 2048.f + 1.e-6f);
  float4 dots = 0;
  for (uint i = 0; i < 8; ++i) {
    const uint at = first + i * 256;
    const float v = x[i] * scale * norm[at];
    normalized[base + at] = bfloat(v);
    qwen_table(table, at, group.y, bfloat(v));
    if (p[0])
      for (uint j = 0; j < 4; ++j)
        dots[j] += inject[j * 8192 + at] * v;
  }
  if (!p[0])
    return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  dots = simd_sum(dots);
  if (!lane)
    for (uint j = 0; j < 4; ++j)
      scratch[sg * 4 + j] = dots[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto parts = partials + group.y * 16;
  if (tid < 4) {
    float own = 0.f;
    for (uint g = 0; g < 8; ++g)
      own += scratch[g * 4 + tid];
    parts[group.x * 4 + tid] = own;
  }
  if (!split_arrive_last(counters + group.y, 4, tid, &arrival))
    return;
  if (tid < 4) {
    float d = 0.f;
    for (uint j = 0; j < 4; ++j)
      d += parts[j * 4 + tid];
    weights[group.y * 4 + tid] = 2.f * qwen_sigmoid(d * .25f);
  }
  split_release(counters + group.y, tid);
}

// The prefill up projection and residual mix consume their gates together.
// From shared/gguf_linear.metal and common/{gguf_staged_tile,gguf_tile}.h.
template <class F> struct StagedColumn {
  device uchar *w0, *w1, *meta;
  typename F::Payload packed;
  typename F::Meta hdr;
  void begin(device uchar *p0, device uchar *p1, device uchar *m, uint input_size, uint origin, uint column,
             uint first, bool any) thread {
    const uint groups = input_size / 32, units = groups / F::MetaGroups;
    const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + column;
    w0 = p0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
    w1 = p1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
    meta = m + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
    if (any)
      packed =
          F::load(w0 + ulong(first) * QUANT_TILE_ROWS * F::P0, w1 + ulong(first) * QUANT_TILE_ROWS * F::P1);
    hdr = F::loadMeta(meta + ulong(first / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  }
  template <bool Wide = false>
  void stage(uint step, threadgroup half2 *tl, threadgroup half *stage, uint lane) thread {
    dequant32<F, Wide>(packed, hdr, step % F::MetaGroups, tl, stage + lane * GGUF_STAGED_STEP);
  }
  // `next`'s meta unit is loaded only when it enters a new one.
  void load(uint step, uint next) thread {
    packed = F::load(w0 + ulong(next) * QUANT_TILE_ROWS * F::P0, w1 + ulong(next) * QUANT_TILE_ROWS * F::P1);
    const uint unit = next / F::MetaGroups;
    if (unit != step / F::MetaGroups)
      hdr = F::loadMeta(meta + ulong(unit) * QUANT_TILE_ROWS * F::MetaBytes);
  }
};

// A mix's prefill tile, one simdgroup's, over all of K: its columns are groups of GroupCols, group_stride apart. Not in
// gguf_staged_steps, which Apple9 miscompiled with the groups in it under shader validation.
template <class F, ushort Rows, ushort GroupCols, class Acc>
inline void gguf_staged_group_steps(device bfloat *input, device uchar *w0, device uchar *w1,
                                    device uchar *meta, uint input_size, uint origin, uint group_stride,
                                    threadgroup half *stage, threadgroup half2 *tl, uint lane,
                                    thread Acc &acc) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  static_assert(GroupCols < Cols && Cols % GroupCols == 0, "the tile's columns are whole groups");
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor =
      matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols},
                                                                array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols},
                                                                array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0), b1 = bt1.slice<KS, Cols>(0, 0);
  StagedColumn<F> weights;
  weights.begin(w0, w1, meta, input_size, origin + lane / GroupCols * group_stride, lane % GroupCols, 0, true);
  const uint steps = input_size / KS;
  for (uint step = 0; step < steps; ++step) {
    weights.template stage<(Rows >= 32)>(step, tl, stage + step % 2 * (KS * Cols), lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps)
      weights.load(step, step + 1);
    auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
    if (step % 2)
      operation.run(a_slice, b1, acc);
    else
      operation.run(a_slice, b0, acc);
  }
}

inline float4 hyper_mix_accum(float4 sum, float4 v, float4 g) {
#pragma clang fp reassociate(on)
  return sum + v * (1.f / (1.f + fast::exp2(-1.44269504089f * g)));
}
inline bfloat4 hyper_mix_finish(float4 sum) {
  return bfloat4(sum * .25f);
}
// A hyper-connection mix's up projection that applies the mix at once, so that no gate rows reach memory.
// normalized(row, column, stream) gives four values from `column` on.
constant constexpr ushort kMixColumns = GGUF_STAGED_COLUMNS / 4;
template <class F, ushort Rows, class Normalized>
__attribute__((always_inline)) inline void
gguf_prefill_mix_rows(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                      Normalized normalized, device bfloat *output, uint input_size, uint width, uint column0,
                      uint rows, threadgroup half *stage, threadgroup half2 *tl, uint lane) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  static_assert(Rows * Cols <= kStagedSimdgroupStage, "a group's gates fit in its simdgroup's stages");
  const uint hidden = width / 4;
  auto acc = staged_accumulator<Rows, Cols, KS>(input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_group_steps<F, Rows, kMixColumns>(input, w0, w1, meta, input_size, column0, hidden, stage, tl,
                                                lane, acc);
  threadgroup bfloat *gates = reinterpret_cast<threadgroup bfloat *>(stage);
  // Without a threadgroup barrier here the driver of macOS 26.5 gives wrong rows.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gguf_elements(acc, [&](uint row, uint column, float v) { gates[row * Cols + column] = bfloat(v); });
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < rows * kMixColumns / 4; i += 32) {
    const uint row = i / (kMixColumns / 4), column = i % (kMixColumns / 4) * 4;
    float4 sum = 0.0f;
    for (uint s = 0; s < 4; ++s)
      sum = hyper_mix_accum(
          sum, normalized(row, column0 + column, s),
          float4(*reinterpret_cast<threadgroup bfloat4 *>(gates + row * Cols + s * kMixColumns + column)));
    *reinterpret_cast<device bfloat4 *>(output + ulong(row) * hidden + column0 + column) =
        hyper_mix_finish(sum);
  }
}

kernel void qwen_hc_up(device bfloat *x [[buffer(0)]], device uchar *w [[buffer(1)]],
                       device const bfloat *norm [[buffer(2)]], device bfloat *out [[buffer(3)]],
                       constant uint *p [[buffer(15)]], uint group [[threadgroup_position_in_grid]],
                       uint size [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  const uint2 at = row_group_walk(group, size, size / 128, 2);
  const uint whole = p[1], first = min(at.y, whole) * 48 + (at.y - min(at.y, whole)) * 32;
  const uint col = (2 * at.x + sg) * kMixColumns;
  const auto mix = [&](auto size) __attribute__((always_inline)) {
    constexpr ushort Rows = decltype(size)::value;
    gguf_prefill_mix_rows<FmtQ80, Rows>(
        x + first * 256, w, w + p[2], w + p[3],
        [&](uint row, uint column, uint stream) __attribute__((always_inline)) {
          return float4(
              *reinterpret_cast<device const bfloat4 *>(norm + ((first + row) * 4 + stream) * 2048 + column));
        },
        out + first * 2048, 256, 8192, col, min(p[0] - first, uint(Rows)), stage + sg * kStagedSimdgroupStage,
        nullptr, lane);
  };
  if (at.y < whole)
    mix(integral_constant<ushort, 48>());
  else
    mix(integral_constant<ushort, 32>());
}

// No later layer reads the final feed-forward block's prompt rows. The
// language head needs one, including its pending attention residual.
kernel void qwen_last_row(device float4 *streams [[buffer(0)]], device float4 *branch [[buffer(1)]],
                          device float4 *weights [[buffer(2)]], constant uint &last [[buffer(15)]],
                          uint index [[thread_position_in_grid]]) {
  streams[index] = streams[last * 2048 + index];
  if (index < 512)
    branch[index] = branch[last * 512 + index];
  if (!index)
    weights[0] = weights[last];
}
