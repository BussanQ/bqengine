// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/normalization.metal
// and kernels/common/rms_inverse.h. BQEngine changes: fixed 2304 channels,
// round the input embedding before normalization, widen BF16 for the residual.
// See README.md and THIRD_PARTY_NOTICES.

template<class Out>
inline void ink_normalize(device const float *input, device const float *weight,
                          device Out *output, uint row, uint tid, uint sg, uint lane,
                          threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  float sum = 0.f;
  float x[9];
#pragma unroll
  for (uint i=0; i<9; ++i) {
    x[i] = float(bfloat(input[row*2304 + tid + 256*i]));
    sum += x[i] * x[i];
  }
  sum = simd_sum(sum);
  if (lane == 0) reductions[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.f;
    for (uint i=0; i<8; ++i) total += reductions[i];
    reductions[0] = rsqrt(total / 2304.f + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint i=0; i<9; ++i) {
    uint column=tid + 256*i;
    output[row*2304+column] = Out(bfloat((x[i]*reductions[0])*weight[column]));
  }
}

kernel void ink_tile_embed(device float *input [[buffer(0)]], device const float *weight [[buffer(1)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[8];
  ink_normalize(input,weight,input,row,tid,sg,lane,sums);
}

kernel void ink_tile_norm(device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]],
                          device bfloat *output [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[8];
  ink_normalize(input,weight,output,row,tid,sg,lane,sums);
}
