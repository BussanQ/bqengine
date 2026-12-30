// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/moe.metal.
// BQEngine: one 256-expert softmax. The shared gate has its own slot,
// so the ranked arrays retain their original eight-entry stride.
kernel void qwen_route(device const float *logits [[buffer(0)]], device const bfloat *input [[buffer(1)]],
                       device const float *gate [[buffer(2)]], device uint *ids [[buffer(3)]],
                       device float *weights [[buffer(4)]], device float *shared [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float ordered[8], partials[8];
  float scalar = 0;
  for (uint c = tid; c < 2048; c += 256)
    scalar += float(input[row * 2048 + c]) * gate[c];
  scalar = simd_sum(scalar);
  if (!lane)
    partials[sg] = scalar;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg)
    return;
  if (!lane) {
    float total = 0.f;
    for (uint i = 0; i < 8; ++i)
      total += partials[i];
    shared[row] = qwen_sigmoid(total);
  }
  float values[8];
  for (uint j = 0; j < 8; ++j)
    values[j] = logits[row * 256 + lane + j * 32];
  // Keep a single selection loop in the instruction cache.
#pragma clang loop unroll(disable)
  for (uint rank = 0; rank < 8; ++rank) {
    float best = -INFINITY;
    uint slot = 0;
    for (uint j = 0; j < 8; ++j) {
      if (values[j] > best) {
        best = values[j];
        slot = j;
      }
    }
    const float high = simd_max(best);
    const uint candidate = best == high ? lane + slot * 32 : ~0u;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      values[slot] = -INFINITY;
    if (!lane) {
      ids[row * 8 + rank] = winner;
      ordered[rank] = high;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 8) {
    float sum = 0.f;
    for (uint j = 0; j < 8; ++j)
      sum += fast::exp2((ordered[j] - ordered[0]) * 1.44269504089f);
    weights[row * 8 + lane] = fast::exp2((ordered[lane] - ordered[0]) * 1.44269504089f) / sum;
  }
}
