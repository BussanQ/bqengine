// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, kernels/common/{attention_qkv_prepare,
// rms_inverse,paged_attention_tile,sparse_attention_tile,attention_gate}.h
// and shared/{rope,block_indexer,sparse_attention}.metal.
// BQEngine keeps K/V and the pooled index in one row and names tree ancestors
// with a packed path. Only text positions, two KV heads and BF16 storage.
// See README.md and THIRD_PARTY_NOTICES.
#pragma clang fp reassociate(on)
struct QwenAttention {
  uint start, rows, stride, splits;
};

kernel void qwen_rope(device const float *freq [[buffer(0)]], device float2 *table [[buffer(1)]],
                      constant uint *paths [[buffer(14)]], constant uint &start [[buffer(15)]],
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const float angle = float(start + qwen_depth(paths, row)) * freq[lane];
  table[row * 32 + lane] = float2(cos(angle), sin(angle));
}

inline float qwen_rms_inverse(float square, threadgroup float *sums, uint tid) {
#pragma clang fp reassociate(off)
  const float sum = simd_sum(square);
  if (tid % 32 == 0)
    sums[tid / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.f;
    for (uint i = 0; i < 8; ++i)
      total += sums[i];
    sums[0] = rsqrt(total / 256 + 1.e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sums[0];
}

// The head is rounded before rotation. Rotating the full precision norm
// changes the cached keys even when the projection already holds BF16.
kernel void qwen_qkv(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                     device const float *v [[buffer(2)]], device const float *qn [[buffer(3)]],
                     device const float *kn [[buffer(4)]], device const float2 *rope [[buffer(5)]],
                     device bfloat *queries [[buffer(6)]], device bfloat *kv [[buffer(7)]],
                     constant QwenAttention &p [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  threadgroup bfloat normalized[256];
  const uint row = group.y, h = group.x;
  const uint ki = row * 512 + (h - 16) * 256 + tid;
  const bool query = h < 16;
  const float x = query ? q[(row * 16 + h) * 512 + tid] : k[ki];
  const float inv = qwen_rms_inverse(x * x, sums, tid);
  normalized[tid] = bfloat(x * inv * (query ? qn[tid] : kn[tid]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat result = normalized[tid];
  if (tid < 64) {
    const uint i = tid % 32;
    const float2 r = rope[row * 32 + i];
    const float a = float(normalized[i]), b = float(normalized[i + 32]);
    // The source contracts the term containing the first component in both halves.
    result = tid < 32 ? bfloat(fma(a, r.x, -(b * r.y))) : bfloat(fma(a, r.y, b * r.x));
  }
  if (query)
    queries[((h / 8 * p.stride + row) * 8 + h % 8) * 256 + tid] = result;
  else {
    const uint at = (p.start + row) * 1152 + (h - 16) * 256 + tid;
    kv[at] = result;
    kv[at + 512] = bfloat(v[ki]);
  }
}

kernel void qwen_index_key(device const float *x [[buffer(0)]], device bfloat *kv [[buffer(1)]],
                           constant uint &start [[buffer(15)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  kv[(start + row) * 1152 + 1024 + tid] = bfloat(x[row * 128 + tid]);
}

inline float qwen_index_norm(float value, threadgroup float *scratch, uint tid) {
  const float sum = simd_sum(value * value);
  if (tid % 32 == 0)
    scratch[tid / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.f;
  for (uint g = 0; g < 4; ++g)
    total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(total / 128 + 1.e-6f);
}

inline bfloat qwen_index_rotate(float value, float2 r, threadgroup float *rotated, uint tid) {
  rotated[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32)
    return bfloat(value * r.x - rotated[tid + 32] * r.y);
  if (tid < 64)
    return bfloat(value * r.x + rotated[tid - 32] * r.y);
  return bfloat(value);
}

// The fourth key in a block becomes its pooled key. An incomplete block's
// raw keys remain intact when a speculative suffix is discarded.
kernel void qwen_index_pool(device bfloat *kv [[buffer(0)]], device const float *weight [[buffer(1)]],
                            device const float *freq [[buffer(2)]], constant uint *paths [[buffer(14)]],
                            constant uint &start [[buffer(15)]], uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const uint end = start + qwen_depth(paths, row);
  if (end % 4 != 3)
    return;
  const uint first = end - 3;
  threadgroup float scratch[128];
  float sum = 0.f;
  for (uint t = first; t <= end; ++t) {
    const uint j = t < start ? t : start + qwen_ancestor(paths, row, t - start);
    sum += float(kv[j * 1152 + 1024 + tid]);
  }
  const float mean = sum * .25f;
  const float x = mean * qwen_index_norm(mean, scratch, tid) * weight[tid];
  const float angle = float(first) * freq[tid % 32];
  kv[(start + row) * 1152 + 1024 + tid] = qwen_index_rotate(x, float2(cos(angle), sin(angle)), scratch, tid);
}

kernel void qwen_index_queries(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                               device const float2 *rope [[buffer(2)]], device bfloat *out [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[128];
  const uint i = (group.y * 4 + group.x) * 128 + tid;
  const float v = float(bfloat(x[i]));
  const float y = v * qwen_index_norm(v, scratch, tid) * w[tid];
  out[i] = qwen_index_rotate(y, rope[group.y * 32 + tid % 32], scratch, tid);
}

// Four adjacent prompt rows usually share most of their 512 blocks. Merge
// their ordered lists, keeping one visibility bit per row. Use the dead
// index projection storage for bitmaps, then reuse the input for lists.
constant constexpr uint kListWords = 2112;
kernel void qwen_lists(device const uint *mask [[buffer(0)]], device uint *lists [[buffer(1)]],
                       constant QwenAttention &p [[buffer(15)]], uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint first = group * 4, rows = min(p.rows - first, 4u);
  const uint words = (p.start + p.rows + 127) / 128;
  mask += first * words;
  lists += group * kListWords;
  threadgroup uint counts[8];
  uint base = 0;
  for (uint start = 0; start < words; start += 256) {
    const uint word = start + tid;
    uint4 masks = 0;
    for (uint j = 0; j < rows; ++j)
      if (word < words)
        masks[j] = mask[j * words + word];
    uint bits = masks.x | masks.y | masks.z | masks.w;
    const uint n = popcount(bits), sum = simd_sum(n);
    if (!lane)
      counts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = lane < 8 ? counts[lane] : 0u;
    const uint off = simd_prefix_exclusive_sum(c);
    uint index = base + simd_broadcast(off, sg) + simd_prefix_exclusive_sum(n);
    base += simd_sum(c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    while (bits) {
      const uint bit = ctz(bits);
      const uint4 flags = (masks >> bit) & 1u;
      lists[++index] = ((word * 32 + bit) << 8) | flags.x | (flags.y << 1) | (flags.z << 2) | (flags.w << 3);
      bits &= bits - 1;
    }
  }
  if (!tid)
    lists[0] = base;
}

namespace qwen_attention {
template <uint M> struct Scratch {
  alignas(16) bfloat stage[32 * 256];
  alignas(16) float scores[M * 32];
  alignas(16) bfloat probabilities[M * 32];
  float row_max[M], row_sum[M], previous_scale[M];
  uint entries[8];
  atomic_uint rescale;
};

// Rust binds these as dynamic threadgroup storage. Static allocations
// of this size exceed the device limit with shader instrumentation.
static_assert(sizeof(Scratch<8>) == 18064);
static_assert(sizeof(Scratch<32>) == 22960);

// M rows of 32 scores. A quad reduces a row, with two blocks per lane.
// Accumulate the normalizer in FP32 but stage probabilities in BF16 for PV.
inline void softmax(threadgroup const float *scores, threadgroup bfloat *probabilities,
                    threadgroup float *row_max, threadgroup float *row_sum, threadgroup float *previous_scale,
                    threadgroup atomic_uint *rescale, threadgroup const uint *entries, uint first_position,
                    uint active_rows, uint lane_index) {
  constexpr uint TokensPerLane = 8, Tokens = 32, LanesPerRow = 4;
  constexpr float Scale = .0625f;
  const uint fused_row = lane_index / 4, column = lane_index % 4 * 8;
  const uint row = min(fused_row / 8, active_rows - 1);
  const uint causal_end = first_position + row + 1;
  uint allowed = 0;
#pragma unroll
  for (uint slot = 0; slot < 2; ++slot) {
    const uint entry = entries[column / 4 + slot];
    if (!((entry >> row) & 1u))
      continue;
    const uint first = (entry >> 8) * 4;
#pragma unroll
    for (uint t = 0; t < 4; ++t)
      if (first + t < causal_end)
        allowed |= 1u << (slot * 4 + t);
  }
  float score[TokensPerLane];
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    float value = scores[fused_row * Tokens + column + j];
    score[j] = (allowed >> j) & 1u ? value * Scale : -INFINITY;
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j)
    local_max = max(local_max, score[j]);
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  if (LanesPerRow == 4)
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = (allowed >> j) & 1u ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  if (LanesPerRow == 4)
    local_sum += simd_shuffle_xor(local_sum, 2);
  if (column == 0) {
    const float scale =
        next_max == -INFINITY || next_max == previous_max ? 1.0f : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j)
    probabilities[fused_row * Tokens + column + j] = bfloat(probability[j]);
}

inline uint count_tokens(uint n) {
  return n / 4 > 512 ? 2048 + n % 4 : n;
}
// Equal shares in 32-token steps. Choose the share from each logical
// history, so advancing through a tree or one row at a time is identical.
inline uint split_width(uint n) {
  const uint blocks = (count_tokens(n) + 3) / 4;
  return ((blocks + 15) / 16 + 7) / 8 * 8;
}

template <uint Rows>
inline void attend(device bfloat *query, device const bfloat *kv, device const uint *lists,
                   device float *partials, device float2 *statistics, constant QwenAttention &p,
                   constant uint *paths, uint2 group, uint tid, threadgroup Scratch<Rows * 8> &scratch) {
  constexpr ushort M = Rows * 8, D = 256, N = 32;
  // Schedule the two KV heads of a verification split next to
  // each other. Keep the partials in the original reduction order.
  if (Rows == 1)
    group.x = (group.x % 2) * p.splits + group.x / 2;
  constexpr ushort Groups = Rows == 1 ? 4 : 8;
  const uint head = group.x / p.splits, split = group.x % p.splits;
  const uint first = Rows * group.y, rows = min(Rows, p.rows - first);
  const uint position = p.start + qwen_depth(paths, first), tokens = position + rows;
  const bool listed = Rows == 4 && (p.start + p.rows) / 4 > 512;
  device const uint *list = lists + (Rows == 4 ? group.y * kListWords : first * 512);
  const uint count = listed ? list[0] : (count_tokens(tokens) + 3) / 4;
  const uint width = Rows == 4 ? count : split_width(tokens);
  const uint begin = split * width, end = min(count, begin + width);
  if (begin >= end)
    return;
  if (tid < M) {
    scratch.row_max[tid] = -INFINITY;
    scratch.row_sum[tid] = 0.f;
  }
  device bfloat *tile_queries = query + (head * p.stride + first) * 8 * D;
  auto qt = tensor(tile_queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto kv_stage = tensor(scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);
  constexpr auto qk_desc =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc =
      matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<Groups>> qk;
  matmul2d<pv_desc, execution_simdgroups<Groups>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(stage0), float>();
  const bool full = uint(running.get_capacity()) * (Groups * 32) == uint(M) * D;
#pragma unroll
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (full || running.is_valid_element(i))
      running[i] = 0.f;
  auto load_meta = [&](uint step) {
    if (tid < 8) {
      const uint i = step + tid;
      uint entry = 0;
      if (i < end) {
        if (listed)
          entry = list[i + 1];
        else {
          const uint b = tokens / 4 <= 512 ? i : i < 512 ? list[i] : tokens / 4;
          entry = (b << 8) | 15;
        }
      }
      scratch.entries[tid] = entry;
    }
  };
  load_meta(begin);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = begin; step < end; step += 8) {
    // Assign 16 lanes per four-token block in decode, 32 in prefill.
    constexpr uint Lanes = Groups * 32 / 8;
    const uint block = scratch.entries[tid / Lanes] >> 8;
    const uint col = (tid % Lanes) * (D / Lanes);
    const uint dst = (tid / Lanes * 4) * 256 + col;
    uint offsets[4];
#pragma unroll
    for (uint t = 0; t < 4; ++t) {
      uint i = min(block * 4 + t, tokens - 1);
      if (Rows == 1 && i >= p.start)
        i = p.start + qwen_ancestor(paths, first, i - p.start);
      offsets[t] = i * 1152 + head * 256 + col;
    }
    auto gather = [&](uint offset) {
#pragma unroll
      for (uint t = 0; t < 4; ++t)
        for (uint c = 0; c < D / Lanes; c += 8)
          *((threadgroup uint4 *)(scratch.stage + dst + t * 256 + c)) =
              *((device const uint4 *)(kv + offsets[t] + offset + c));
    };
    gather(0);
    if (!tid)
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, scores);
    scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gather(512);
    if (tid < M * 4)
      softmax(scratch.scores, scratch.probabilities, scratch.row_max, scratch.row_sum, scratch.previous_scale,
              &scratch.rescale, scratch.entries, position, rows, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!full && !running.is_valid_element(i))
          continue;
        running[i] *= scratch.previous_scale[running.get_multidimensional_index(i)[1]];
      }
    }
    if (step + 8 < end)
      load_meta(step + 8);
    pv.run(p0, stage0, running);
    if (step + 8 < end)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint part = (group.y * 2 * p.splits + group.x) * M;
  auto target = tensor(partials + part * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  running.store(target.template slice<D, M>(0, 0));
  if (tid < M)
    statistics[part + tid] = float2(scratch.row_max[tid], scratch.row_sum[tid]);
}
} // namespace qwen_attention

#define QWEN_ATTEND(Rows)                                                                                      \
  kernel void qwen_attend##Rows(device bfloat *query [[buffer(0)]], device const bfloat *kv [[buffer(1)]],     \
                                device const uint *lists [[buffer(2)]], device float *partial [[buffer(3)]],   \
                                device float2 *statistics [[buffer(4)]], constant uint *paths [[buffer(14)]],  \
                                constant QwenAttention &p [[buffer(15)]],                                      \
                                uint2 group [[threadgroup_position_in_grid]],                                  \
                                uint tid [[thread_index_in_threadgroup]],                                     \
                                threadgroup qwen_attention::Scratch<Rows * 8> *scratch [[threadgroup(0)]]) {  \
    qwen_attention::attend<Rows>(query, kv, lists, partial, statistics, p, paths, group, tid, *scratch);      \
  }
QWEN_ATTEND(4)
QWEN_ATTEND(1)
#undef QWEN_ATTEND

kernel void qwen_reduce(device const float *partial [[buffer(0)]],
                        device const float2 *statistics [[buffer(1)]], device const float *qg [[buffer(2)]],
                        device bfloat *out [[buffer(3)]], device bfloat *table [[buffer(4)]],
                        constant uint *paths [[buffer(14)]], constant QwenAttention &p [[buffer(15)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float2 weights[32];
  const uint h = group.x, row = group.y;
  float v = 0.f;
  if (p.splits == 1) {
    const uint idx = (((row / 4) * 2 + h / 8) * 4 + row % 4) * 8 + h % 8;
    const float d = statistics[idx].y;
    v = d > 0.f ? partial[idx * 256 + tid] / d : 0.f;
  } else {
    const uint n = p.start + qwen_depth(paths, row) + 1;
    const uint blocks = (qwen_attention::count_tokens(n) + 3) / 4;
    const uint width = qwen_attention::split_width(n);
    const uint written = (blocks + width - 1) / width;
    const uint idx = (row * 2 + h / 8) * p.splits * 8 + h % 8;
    if (tid < 32) {
      const float2 stat = tid < written ? statistics[idx + tid * 8] : float2(-INFINITY, 0.f);
      const float maximum = simd_max(stat.x);
      weights[tid] = float2(fast::exp(stat.x - maximum), stat.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float numerator = 0.f, denominator = 0.f;
    for (uint i = 0; i < written; ++i) {
      const float2 w = weights[i];
      numerator += w.x * partial[(idx + i * 8) * 256 + tid];
      denominator += w.x * w.y;
    }
    v = denominator > 0.f ? numerator / denominator : 0.f;
  }
  const uint head = row * 16 + h;
  const bfloat value = bfloat(float(bfloat(v)) * qwen_sigmoid(qg[head * 512 + 256 + tid]));
  if (p.splits == 1)
    out[head * 256 + tid] = value;
  else
    qwen_table(table, h * 256 + tid, row, value);
}
#pragma clang fp reassociate(off)
