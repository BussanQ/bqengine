// SPDX-License-Identifier: Apache-2.0
// Splash builds PLE separately with the default Metal math mode. The
// shared GGUF translation unit disables reassociation for split reductions.
#pragma clang fp reassociate(on)
// Adapted from incoai/splash 1.9.3, shared/ngram_embedding.metal and
// common/hyper_streams.h. One lane, FP32 streams, native BF16 inputs,
// BQEngine's ring history and packed tree paths. See THIRD_PARTY_NOTICES.
constant constexpr uint kRowThreads = 256;
constant constexpr uint kSimdgroups = kRowThreads / 32;
constant constexpr uint kStreams = 4;

// Every thread gets the sums over the threadgroup, one per stream.
inline void reduce_streams(thread float (&values)[kStreams], uint streams, threadgroup float *scratch,
                           uint lane, uint sg) {
  for (uint s = 0; s < streams; ++s) {
    const float sum = simd_sum(values[s]);
    if (lane == 0)
      scratch[sg * kStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < streams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g)
      total += scratch[g * kStreams + s];
    values[s] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct QwenNgram {
  uint rows, hidden, streams, taps, dilation, start;
};
// Per stream: sigmoid of the signed square root of the scaled dot of the normalized key and stream gates the value.
// Writes the gated values (fp32) and their per-stream normalization (bf16), the dilated convolution's input.
constant constexpr float kNgramScoreFloor = 1e-6f;
kernel void qwen_ple_gate(device const bfloat *key [[buffer(0)]], device const bfloat *value [[buffer(1)]],
                          device const float *streams [[buffer(2)]], device const float *key_norm [[buffer(3)]],
                          device const float *query_norm [[buffer(4)]],
                          device const float *convolution_norm [[buffer(5)]], device float *gated [[buffer(6)]],
                          device bfloat *convolution_input [[buffer(7)]], constant QwenNgram &p [[buffer(15)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  if (row >= p.rows)
    return;
  const uint width = p.streams * p.hidden;
  device const bfloat *k = key + ulong(row) * width;
  device const float *x = streams + ulong(row) * width;
  device const bfloat *v = value + ulong(row) * p.hidden;
  float key_sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f}, query_sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < p.streams; ++s)
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const float kv = float(k[s * p.hidden + d]), qv = float(x[s * p.hidden + d]);
      key_sums[s] += kv * kv;
      query_sums[s] += qv * qv;
    }
  reduce_streams(key_sums, p.streams, scratch, lane, sg);
  reduce_streams(query_sums, p.streams, scratch, lane, sg);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < p.streams; ++s) {
    const float ks = rsqrt(key_sums[s] / p.hidden + 1.e-6f);
    const float qs = rsqrt(query_sums[s] / p.hidden + 1.e-6f);
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const uint c = s * p.hidden + d;
      dots[s] += (float(k[c]) * ks * key_norm[c]) * (float(x[c]) * qs * query_norm[c]);
    }
  }
  reduce_streams(dots, p.streams, scratch, lane, sg);
  float gate[kStreams];
  for (uint s = 0; s < p.streams; ++s) {
    const float score = dots[s] / sqrt(float(p.hidden));
    gate[s] = qwen_sigmoid(sign(score) * sqrt(max(abs(score), kNgramScoreFloor)));
  }
  // Every stream holds the value times one gate, so one sum serves all norms.
  float value_sum = 0.0f;
  for (uint d = tid; d < p.hidden; d += kRowThreads) {
    const float vv = float(v[d]);
    value_sum += vv * vv;
  }
  float value_sums[kStreams] = {value_sum, 0.0f, 0.0f, 0.0f};
  reduce_streams(value_sums, 1, scratch, lane, sg);
  device float *g = gated + ulong(row) * width;
  device bfloat *out = convolution_input + ulong(row) * width;
  for (uint s = 0; s < p.streams; ++s) {
    const float cs = rsqrt(gate[s] * gate[s] * value_sums[0] / p.hidden + 1.e-6f);
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const uint c = s * p.hidden + d;
      const float gv = float(v[d]) * gate[s];
      g[c] = gv;
      out[c] = bfloat(gv * cs * convolution_norm[c]);
    }
  }
}
// A path word contains the logical depth above eight three-bit row indices.
inline uint qwen_depth(constant uint *paths, uint row) {
  return paths[0] ? paths[1 + row] >> 24 : row;
}
inline uint qwen_ancestor(constant uint *paths, uint row, uint depth) {
  return paths[0] ? (paths[1 + row] >> (3 * depth)) & 7u : depth;
}

kernel void qwen_ple_add(device float *streams [[buffer(0)]], device const float *gated [[buffer(1)]],
                         device const bfloat *input [[buffer(2)]], device float *history [[buffer(3)]],
                         device const float *taps [[buffer(4)]], constant uint *paths [[buffer(14)]],
                         constant QwenNgram &p [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, c = group.y * kRowThreads + tid;
  const int depth = int(qwen_depth(paths, row));
  float sum = 0.f;
  for (uint k = 0; k < p.taps; ++k) {
    const int t = depth - int((p.taps - 1 - k) * p.dilation);
    const float v = t >= 0 ? float(input[qwen_ancestor(paths, row, uint(t)) * 8192 + c])
                           : (int(p.start) + t >= 0 ? history[((p.start + t) % BQ_RING) * 8192 + c] : 0.f);
    sum += taps[c * p.taps + k] * v;
  }
  const uint index = row * 8192 + c;
  streams[index] += gated[index] + qwen_silu(sum);
  if (p.rows + 9 <= BQ_RING)
    history[((p.start + row) % BQ_RING) * 8192 + c] = float(input[index]);
}

kernel void qwen_ple_history(device const bfloat *input [[buffer(0)]], device float *history [[buffer(1)]],
                             constant uint *p [[buffer(15)]], uint2 tid [[thread_position_in_grid]]) {
  const uint row = tid.y + p[1];
  history[((p[0] + row) % BQ_RING) * 8192 + tid.x] = float(input[row * 8192 + tid.x]);
}

#pragma clang fp reassociate(off)
