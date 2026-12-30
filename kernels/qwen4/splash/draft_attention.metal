// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, kernels/decode/draft.metal,
// common/{rms_inverse,draft_context_kv}.h and shared/normalization.metal.
// BQEngine keeps the existing row-addressable KV checkpoint layout. Stage
// its most recent window by head before the four attention splits.
// See README.md and THIRD_PARTY_NOTICES.
#pragma clang fp reassociate(on)
namespace qwen_draft {
constant constexpr ushort kHeads = 16, kRows = 8;
constant constexpr ushort kWindow = 2048, kDim = 128, kTile = 128, kM = 32;
constant constexpr uint kPartial = kM * (kDim + 2);
constant constexpr uint kSplits = 4, kQueries = kHeads * kRows * kDim, kKeys = 2 * kRows * kDim;

inline float inverse_rms(float sum, uint width, threadgroup float *reductions, uint tid) {
#pragma clang fp reassociate(off)
  sum = simd_sum(sum);
  if (tid % 32 == 0)
    reductions[tid / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float total = 0.f;
    for (uint i = 0; i < 8; ++i)
      total += reductions[i];
    reductions[0] = rsqrt(total / width + 1.e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return reductions[0];
}

// Norm inputs and residuals occupy FP32 slots shared with the target,
// with the draft's BF16 rounding boundaries preserved.
[[host_name("qwen_draft_norm")]]
kernel void qwen_draft_norm(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  threadgroup float partial[8];
  x += row * 2048;
  out += row * 2048;
  float v[8], sum = 0.f;
  for (uint j = 0; j < 8; ++j) {
    v[j] = x[tid + 256 * j];
    sum += v[j] * v[j];
  }
  const float scale = inverse_rms(sum, 2048, partial, tid);
  for (uint j = 0; j < 8; ++j)
    out[tid + 256 * j] = bfloat(v[j] * scale * weight[tid + 256 * j]);
}
[[host_name("qwen_draft_conv")]]
kernel void qwen_draft_conv(device const float *x [[buffer(0)]], device const float *dynamic [[buffer(1)]],
                            device const float *base [[buffer(2)]], device float *residual [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.y, col = group.x * 256 + tid, at = row * 2048 + col;
  const uint ch = row * 512 + 256 + col / 16;
  float v = x[at] * (base[4096 + col] + dynamic[ch]);
  if (row)
    v += x[at - 2048] * (base[6144 + col] + dynamic[ch + 128]);
  residual[at] = float(bfloat(v + residual[at]));
}

[[host_name("qwen_draft_rope")]]
kernel void qwen_draft_rope(device const float *freq [[buffer(0)]], device float2 *rope [[buffer(1)]],
                            constant uint *paths [[buffer(14)]], constant uint &start [[buffer(15)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const float angle = float(start + qwen_depth(paths, row)) * freq[tid];
  rope[row * 64 + tid] = float2(cos(angle), sin(angle));
}

// Context projections update the persistent ring. A noise block keeps its
// eight tentative K/V rows separate until the target injects real features.
[[host_name("qwen_draft_qkv")]]
kernel void qwen_draft_qkv(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                           device const float *v [[buffer(2)]], device const float *qn [[buffer(3)]],
                           device const float *kn [[buffer(4)]], device const float2 *rope [[buffer(5)]],
                           device bfloat *cache [[buffer(6)]], device bfloat *scratch [[buffer(7)]],
                           constant uint *p [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  threadgroup bfloat head[kDim];
  const bool context = p[2], query = !context && group.x < kHeads;
  const uint h = context || query ? group.x : group.x - kHeads;
  const uint row = min(group.y, p[1] - 1), col = h * kDim + tid;
  const uint slot = (p[0] + row) % 4096;
  device bfloat *target = context ? cache + slot * 512 + h * kDim
                                  : scratch + (query ? 0u : kQueries) + (h * kRows + group.y) * kDim;
  float x = 0.f;
  if (tid < kDim) {
    x = query ? q[row * 2048 + col] : k[row * 256 + col];
    if (!query) {
      const bfloat value = bfloat(v[row * 256 + col]);
      if (context)
        target[256 + tid] = value;
      else
        scratch[kQueries + kKeys + col * kRows + group.y] = value;
    }
  }
  const float scale = inverse_rms(x * x, kDim, reductions, tid);
  if (tid < kDim)
    head[tid] = bfloat(x * scale * (query ? qn[tid] : kn[tid]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 64) {
    const float a = float(head[tid]), b = float(head[tid + 64]);
    const float2 r = rope[row * 64 + tid];
    target[tid] = bfloat(fma(a, r.x, -(b * r.y)));
    target[tid + 64] = bfloat(fma(a, r.y, b * r.x));
  }
}

// In the transient view the value dimension is contiguous across positions.
// Fill the last tile through its padding so masked products never see NaN.
// Copy raw BF16 bits, including subnormals, even with shader validation.
[[host_name("qwen_draft_window")]]
kernel void qwen_draft_window(device const ushort4 *kv [[buffer(0)]], device ushort4 *transposed [[buffer(1)]],
                              constant uint &start [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup ushort values[16][128];
  const uint h = group.y, base = group.x * 16;
  for (uint i = tid; i < 512; i += 256) {
    const uint row = i / 32, slot = base + row, d = i % 32;
    const uint back = (start - 1 - slot) % kWindow;
    const uint src = ((start - 1 - back) % 4096) * 128 + h * 32 + d;
    transposed[(h * kWindow + slot) * 32 + d] = back < start ? kv[src] : ushort4(0);
    const ushort4 v = back < start ? kv[src + 64] : ushort4(0);
    for (uint j = 0; j < 4; ++j)
      values[row][4 * d + j] = v[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 512; i += 256) {
    const uint col = i / 4, j = (i % 4) * 4;
    const uint at = 2 * kWindow * kDim + (h * kDim + col) * kWindow + base + j;
    transposed[at / 4] = ushort4(values[j][col], values[j + 1][col], values[j + 2][col], values[j + 3][col]);
  }
}
template <uint Rows, bool Causal>
inline void draft_attention_split_phase(device bfloat *queries, device bfloat *keys, device bfloat *values,
                                        device bfloat *query_keys, device bfloat *query_values,
                                        device float *partial, uint value_stride, uint cache_length, uint split,
                                        uint splits, threadgroup float *score_storage,
                                        threadgroup float *row_max, threadgroup float *row_sum,
                                        threadgroup float *previous_scale, uint thread_index, uint lane,
                                        uint simd_group) {
  constexpr ushort M = kM, N = kTile, D = kDim, TileK = 64;
  constexpr uint Window = kWindow;
  uint common_start = cache_length >= Window - 1 ? cache_length - (Window - 1) : 0;
  uint old_count = cache_length - common_start;
  uint physical_start = common_start % Window;
  // Live tiles: [0, wrapped) when the window wraps, then [resume, tail_end), none twice.
  uint physical_end = physical_start + old_count;
  uint wrapped = physical_end > Window ? (physical_end - Window + N - 1) / N : 0;
  uint tail_end = (min(physical_end, Window) + N - 1) / N;
  uint resume = max(physical_start / N, wrapped);
  uint live_tiles = wrapped + tail_end - resume;
  // A split with nothing to add leaves only row maxima of -inf, which the reduce skips.
  if (split >= live_tiles && split + 1 != splits) {
    if (thread_index < M)
      partial[M * D + thread_index] = -INFINITY;
    return;
  }
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  constexpr auto qk_descriptor = matmul2d_descriptor(M, N, TileK, false, true, false);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  auto q0 = qt.slice<TileK, M>(0, 0);
  auto pt = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto p0 = pt.slice<TileK, M>(0, 0);
  auto first_v = tensor(values, dextents<int, 2>{N, D}, array<int, 2>{1, int(value_stride)});
  auto first_v0 = first_v.slice<TileK, D>(0, 0);
  constexpr auto pv_descriptor = matmul2d_descriptor(M, D, TileK, false, true, false);
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
  for (ushort i = 0; i < running.get_capacity(); ++i)
    running[i] = 0.0f;
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint tile = split; tile < live_tiles; tile += splits) {
    uint slot = (tile < wrapped ? tile : resume + tile - wrapped) * N;
    auto kt = tensor(keys + slot * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto k0 = kt.slice<TileK, N>(0, 0);
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    for (ushort i = 0; i < scores.get_capacity(); ++i)
      scores[i] = 0.0f;
    for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
      auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
      auto ks = kt.slice<TileK, N>(chunk * TileK, 0);
      auto partial_scores = qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
      qk.run(qs, ks, partial_scores);
      for (ushort i = 0; i < scores.get_capacity(); ++i) {
        scores[i] += partial_scores[i];
      }
    }
    scores.store(pt.slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort batch = 0; batch < M; batch += 8) {
      ushort matrix_row = batch + simd_group;
      uint proposal_row = matrix_row % Rows;
      uint query_position = cache_length + proposal_row;
      uint row_start = query_position >= Window - 1 ? query_position - (Window - 1) : 0;
      uint hidden_prefix = row_start - common_start;
      float local_scores[4];
      float tile_max = -INFINITY;
      for (ushort i = 0; i < 4; ++i) {
        uint column = lane + i * 32;
        uint key = slot + column;
        uint logical_key = key >= physical_start ? key - physical_start : key + Window - physical_start;
        bool valid = logical_key < old_count && logical_key >= hidden_prefix;
        float score = score_storage[matrix_row * N + column] * 0.08838834765f;
        local_scores[i] = valid ? score : -INFINITY;
        tile_max = max(tile_max, local_scores[i]);
      }
      tile_max = simd_max(tile_max);
      float next_max = max(row_max[matrix_row], tile_max);
      // A row with no visible key so far keeps its state, as exp(-inf - -inf) is NaN.
      bool empty = next_max == -INFINITY;
      float scale = empty ? 1.0f : fast::exp(row_max[matrix_row] - next_max);
      float tile_sum = 0.0f;
      for (ushort i = 0; i < 4; ++i) {
        local_scores[i] = empty ? 0.0f : fast::exp(local_scores[i] - next_max);
        tile_sum += local_scores[i];
      }
      tile_sum = simd_sum(tile_sum);
      if (lane == 0) {
        previous_scale[matrix_row] = scale;
        row_sum[matrix_row] = row_sum[matrix_row] * scale + tile_sum;
        row_max[matrix_row] = next_max;
      }
      for (ushort i = 0; i < 4; ++i) {
        uint column = lane + i * 32;
        score_storage[matrix_row * N + column] = local_scores[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto vt = tensor(values + slot, dextents<int, 2>{N, D}, array<int, 2>{1, int(value_stride)});
    auto v0 = vt.slice<TileK, D>(0, 0);
    auto partial_output = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    for (ushort i = 0; i < partial_output.get_capacity(); ++i) {
      partial_output[i] = 0.0f;
    }
    for (ushort chunk = 0; chunk < N / TileK; ++chunk) {
      auto ps = pt.slice<TileK, M>(chunk * TileK, 0);
      auto vs = vt.slice<TileK, D>(chunk * TileK, 0);
      auto partial_values = pv.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
      pv.run(ps, vs, partial_values);
      for (ushort i = 0; i < partial_output.get_capacity(); ++i) {
        partial_output[i] += partial_values[i];
      }
    }
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      auto index = running.get_multidimensional_index(i);
      running[i] = running[i] * previous_scale[index[1]] + partial_output[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (split + 1 == splits) {
    // Query K/V holds the block's rows; the K=16 padding the MPP value product needs is in threadgroup memory alone.
    constexpr ushort CurrentN = Rows;
    constexpr ushort CurrentValueTile = 16;
    threadgroup float *current_raw_scores = score_storage + M * CurrentValueTile;
    threadgroup bfloat *current_values =
        reinterpret_cast<threadgroup bfloat *>(score_storage + M * CurrentValueTile + M * CurrentN);
    auto current_scores = tensor(current_raw_scores, dextents<int, 2>{CurrentN, M}, array<int, 2>{1, CurrentN});
    constexpr auto current_qk_descriptor = matmul2d_descriptor(M, CurrentN, TileK, false, true, false);
    matmul2d<current_qk_descriptor, execution_simdgroups<8>> current_qk;
    auto current_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN}, array<int, 2>{1, D});
    auto current_k0 = current_kt.slice<TileK, CurrentN>(0, 0);
    auto current =
        current_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(current_k0), float>();
    for (ushort i = 0; i < current.get_capacity(); ++i)
      current[i] = 0.0f;
    for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
      auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
      auto ks = current_kt.slice<TileK, CurrentN>(chunk * TileK, 0);
      auto partial_scores =
          current_qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
      current_qk.run(qs, ks, partial_scores);
      for (ushort i = 0; i < current.get_capacity(); ++i) {
        current[i] += partial_scores[i];
      }
    }
    current.store(current_scores.slice<CurrentN, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort batch = 0; batch < M; batch += 8) {
      ushort matrix_row = batch + simd_group;
      const bool visible = lane < CurrentN && (!Causal || lane <= matrix_row % Rows);
      float score = visible ? current_raw_scores[matrix_row * CurrentN + lane] * 0.08838834765f : -INFINITY;
      float tile_max = simd_max(score);
      float next_max = max(row_max[matrix_row], tile_max);
      float scale = fast::exp(row_max[matrix_row] - next_max);
      float probability = fast::exp(score - next_max);
      float tile_sum = simd_sum(probability);
      if (lane == 0) {
        previous_scale[matrix_row] = scale;
        row_sum[matrix_row] = row_sum[matrix_row] * scale + tile_sum;
        row_max[matrix_row] = next_max;
      }
      if (lane < CurrentValueTile) {
        score_storage[matrix_row * CurrentValueTile + lane] = lane < CurrentN ? probability : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto current_probabilities =
        tensor(score_storage, dextents<int, 2>{CurrentValueTile, M}, array<int, 2>{1, CurrentValueTile});
    auto current_p0 = current_probabilities.slice<CurrentValueTile, M>(0, 0);
    for (uint index = thread_index; index < D * CurrentValueTile; index += 256) {
      uint dimension = index / CurrentValueTile;
      uint token = index % CurrentValueTile;
      current_values[index] = token < CurrentN ? query_values[dimension * CurrentN + token] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto current_vt =
        tensor(current_values, dextents<int, 2>{CurrentValueTile, D}, array<int, 2>{1, int(CurrentValueTile)});
    auto current_v0 = current_vt.slice<CurrentValueTile, D>(0, 0);
    constexpr auto current_pv_descriptor = matmul2d_descriptor(M, D, CurrentValueTile, false, true, false);
    matmul2d<current_pv_descriptor, execution_simdgroups<8>> current_pv;
    auto current_output =
        current_pv
            .template get_destination_cooperative_tensor<decltype(current_p0), decltype(current_v0), float>();
    current_pv.run(current_p0, current_v0, current_output);
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      auto index = running.get_multidimensional_index(i);
      running[i] = running[i] * previous_scale[index[1]] + current_output[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto accumulator = tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  running.store(accumulator.slice<D, M>(0, 0));
  if (thread_index < M) {
    partial[M * D + thread_index] = row_max[thread_index];
    partial[M * D + M + thread_index] = row_sum[thread_index];
  }
}

// Combines the splits in fixed order, so the result does not depend on which finished first; output
// is [proposal row][query head][dim].
template <uint QHeads, uint Rows>
inline void draft_attention_reduce_phase(device const float *partials, device bfloat *output, uint query_group,
                                         uint splits, uint thread_index) {
  constexpr uint M = kM, D = kDim, Stride = kPartial;
  constexpr uint Chunk = D / 8;
  uint row = thread_index / 8;
  uint dim = (thread_index % 8) * Chunk;
  float maximum = -INFINITY;
  for (uint split = 0; split < splits; ++split)
    maximum = max(maximum, partials[split * Stride + M * D + row]);
  float total = 0.0f;
  float accumulated[Chunk];
  for (uint i = 0; i < Chunk; ++i)
    accumulated[i] = 0.0f;
  for (uint split = 0; split < splits; ++split) {
    device const float *partial = partials + split * Stride;
    float split_max = partial[M * D + row];
    // A split with no visible key would add exp(-inf - max) times zero.
    if (split_max == -INFINITY)
      continue;
    float scale = fast::exp(split_max - maximum);
    total += scale * partial[M * D + M + row];
    for (uint i = 0; i < Chunk; ++i)
      accumulated[i] += scale * partial[row * D + dim + i];
  }
  uint proposal_row = row % Rows;
  uint query_head = query_group * (M / Rows) + row / Rows;
  device bfloat *destination = output + (proposal_row * QHeads + query_head) * D + dim;
  for (uint i = 0; i < Chunk; ++i)
    destination[i] = bfloat(accumulated[i] / total);
}

[[host_name("qwen_draft_attend")]]
kernel void
qwen_draft_attend(device bfloat *queries [[buffer(0)]], device bfloat *cache [[buffer(1)]],
                  device float *partials [[buffer(2)]], constant uint &start [[buffer(15)]],
                  uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float workspace[kM * (kTile + 3)];
  const uint kv = group.x / 2;
  draft_attention_split_phase<kRows, true>(
      queries + group.x * kM * kDim, cache + kv * kWindow * kDim, cache + (2 + kv) * kWindow * kDim,
      queries + kQueries + kv * kRows * kDim, queries + kQueries + kKeys + kv * kDim * kRows,
      partials + (group.x * kSplits + group.y) * kPartial, kWindow, start, group.y, kSplits, workspace,
      workspace + kM * kTile, workspace + kM * (kTile + 1), workspace + kM * (kTile + 2), tid, lane, sg);
}
[[host_name("qwen_draft_reduce")]]
kernel void qwen_draft_reduce(device const float *partials [[buffer(0)]], device bfloat *out [[buffer(1)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  draft_attention_reduce_phase<kHeads, kRows>(partials + group * kSplits * kPartial, out, group, kSplits, tid);
}
} // namespace qwen_draft
#pragma clang fp reassociate(off)
