// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, decode/linear_gguf_column.metal
// and common/gguf_column_tile.h. A single final prompt row, with both
// low-rank partitions in one group and no global partial buffers.
// See README.md and THIRD_PARTY_NOTICES.

template <class F, uint K, uint Parts>
inline float qwen_column(device const bfloat *x, device uchar *w, constant uint *layout, uint col, uint part) {
  constexpr uint n = K / 32 / Parts;
  float sums[1];
  column_dot_rows<F, 1>([&](uint) { return x; }, 1, K, w, w + layout[0], w + layout[1], col, part * n,
                        (part + 1) * n, nullptr, sums, true);
  return sums[0];
}

inline float qwen_split_sum(threadgroup const float *parts, uint lane) {
#pragma clang fp reassociate(off)
  float total = 0.f;
  for (uint i = 0; i < 8; ++i)
    total += parts[i * 32 + lane];
  return total;
}

kernel void qwen_column_low(device const bfloat *x [[buffer(0)]], device uchar *w [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], constant uint *layout [[buffer(15)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float parts[512];
  const uint lane = tid % 32, col = group * 32 + lane;
  parts[tid] = qwen_column<FmtQ80, 8192, 16>(x, w, layout, col, tid / 32);
  parts[tid + 256] = qwen_column<FmtQ80, 8192, 16>(x, w, layout, col, 8 + tid / 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    const float value = qwen_split_sum(parts, lane) + qwen_split_sum(parts + 256, lane);
    out[col] = bfloat(qwen_silu(float(bfloat(value)) * .25f));
  }
}

kernel void qwen_column_mix(device const bfloat *x [[buffer(0)]], device uchar *w [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], device const bfloat *normalized [[buffer(3)]],
                            constant uint *layout [[buffer(15)]], uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float parts[4][256];
  const uint lane = tid % 32, col = group * 32 + lane;
  for (uint i = 0; i < 4; ++i)
    parts[i][tid] = qwen_column<FmtQ80, 256, 8>(x, w, layout, i * 2048 + col, tid / 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    float mix = 0.f;
    for (uint i = 0; i < 4; ++i) {
      const float gate = float(bfloat(qwen_split_sum(parts[i], lane)));
      mix += float(normalized[i * 2048 + col]) * qwen_sigmoid(gate);
    }
    out[col] = bfloat(.25f * mix);
  }
}

kernel void qwen_column_vocab(device const bfloat *x [[buffer(0)]], device uchar *w [[buffer(1)]],
                              device float *out [[buffer(2)]], constant uint *layout [[buffer(15)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float parts[256];
  const uint lane = tid % 32, col = group * 32 + lane;
  parts[tid] = qwen_column<FmtQ6K, 2048, 8>(x, w, layout, col, tid / 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32)
    out[col] = qwen_split_sum(parts, lane);
}
