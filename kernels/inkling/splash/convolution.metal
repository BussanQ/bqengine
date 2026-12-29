// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/common/
// {short_convolution_row,relative_attention_store,relative_attention_part}.h
// Also adapted from kernels/shared/short_convolution.metal.
// BQEngine changes: per-visit rings, explicit paths, widened intermediate
// storage and separate convolution dispatches. See README.md and THIRD_PARTY_NOTICES.

#define SHORT_CONVOLUTION_TAPS 4u
// The static taps of a thread's channels, by lag; Lags is float4 for channels [c, c + 4), float for channel c.
template <class Lags>
struct ShortConvolutionTaps {
  Lags lag0, lag1, lag2, lag3;
  ShortConvolutionTaps(device const float *taps, uint c) {
    static_assert(SHORT_CONVOLUTION_TAPS == 4, "a channel's taps are a float4");
    if constexpr (is_same_v<Lags, float4>) {
      device const float4 *channel = reinterpret_cast<device const float4 *>(taps + ulong(c) * SHORT_CONVOLUTION_TAPS);
      const float4 c0 = channel[0], c1 = channel[1], c2 = channel[2], c3 = channel[3];
      lag0 = float4(c0.w, c1.w, c2.w, c3.w);
      lag1 = float4(c0.z, c1.z, c2.z, c3.z);
      lag2 = float4(c0.y, c1.y, c2.y, c3.y);
      lag3 = float4(c0.x, c1.x, c2.x, c3.x);
    } else {
      device const float *channel = taps + ulong(c) * SHORT_CONVOLUTION_TAPS;
      lag0 = channel[3];
      lag1 = channel[2];
      lag2 = channel[1];
      lag3 = channel[0];
    }
  }
};

// bf16(y) of a thread's channels (metal/abi/ShortConvolution.h), the one form every kernel runs so that the bits agree;
// contraction must stay off, or the compiler drops the rounding to bf16.
template <class Lags, class Inputs>
__attribute__((always_inline)) inline Lags short_convolution_y(ShortConvolutionTaps<Lags> taps, float4 dynamic,
                                                               Inputs own, Inputs back1, Inputs back2, Inputs back3,
                                                               float divisor) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  Lags sum = fma(taps.lag0 + dynamic.x, Lags(own), Lags(0.0f));
  sum = fma(taps.lag1 + dynamic.y, Lags(back1), sum);
  sum = fma(taps.lag2 + dynamic.z, Lags(back2), sum);
  sum = fma(taps.lag3 + dynamic.w, Lags(back3), sum);
  return Lags(Inputs((sum + Lags(own)) / divisor));
}

inline uint ink_depth(constant uint *paths, uint row) {
  return paths[0] ? paths[row+1] >> 24 : row;
}
inline uint ink_ancestor(constant uint *paths, uint row, uint depth) {
  return paths[0] ? (paths[row+1] >> (depth*3)) & 7u : depth;
}

// The input and the convolution tape contain exact BF16 values in FP32
// slots. The committed history can cross the ring boundary.
inline float ink_tap_sum(device const float *x, device const float *weights, float4 dynamic,
                         device float *ring, constant uint *paths, uint pos, uint n, uint row,
                         uint c, uint width, uint offset, float divisor) {
  const uint depth = ink_depth(paths, row);
  const auto back = [&](uint k) -> bfloat {
    if (k <= depth) return bfloat(x[ink_ancestor(paths,row,depth-k)*width+c]);
    if (k > pos+depth) return bfloat(0.f);
    return bfloat(ring[((pos+depth-k)%16)*6656+offset+c]);
  };
  const bfloat own = bfloat(x[row*width+c]);
  if (n <= 8) ring[((pos+row)%16)*6656+offset+c] = float(own);
  return short_convolution_y(ShortConvolutionTaps<float>(weights,c),dynamic,own,back(1),back(2),back(3),divisor);
}

inline float ink_clip(float squares, float clip) {
  return min(clip / (sqrt(squares) + 1e-6f), 1.0f);
}

kernel void ink_convolve_kv(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                             device const float *kc [[buffer(2)]], device const float *vc [[buffer(3)]],
                             device const float4 *kd [[buffer(4)]], device const float4 *vd [[buffer(5)]],
                             device float *ring [[buffer(6)]], device bfloat *kv [[buffer(7)]],
                             constant uint *paths [[buffer(14)]], constant uint *p [[buffer(15)]],
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
  const uint row=group.y, base=group.x*128+lane, index=row*8+group.x;
  const float4 dk=p[3]?kd[index]:float4(0), dv=p[3]?vd[index]:float4(0);
  const float divisor=p[3]?3.0f:2.23606797749979f;
  float keys[4], values[4], kk=0, vv=0;
#pragma unroll
  for (uint i=0;i<4;i++) {
    const uint c=base+32*i;
    keys[i]=ink_tap_sum(k,kc,dk,ring,paths,p[0],p[1],row,c,1024,0,divisor);
    values[i]=ink_tap_sum(v,vc,dv,ring,paths,p[0],p[1],row,c,1024,1024,divisor);
    kk+=simd_sum(keys[i]*keys[i]);
    vv+=simd_sum(values[i]*values[i]);
  }
  const float clip=ink_clip(kk,22.627416997969522f);
  const float inverse=rsqrt(vv/128.f+1e-6f);
  const uint dst=((p[0]+row)%p[2])*2048+base;
  for (uint i=0;i<4;i++) {
    kv[dst+32*i]=bfloat(keys[i]*clip);
    kv[dst+1024+32*i]=bfloat(values[i]*inverse);
  }
}

// ShortConvolution.cpp and kernels/shared/short_convolution.metal. Each thread
// carries the last three inputs for four channels through sixteen prompt rows.
// Only the first tile reads the ring, so its owner can also save the new tail
// without racing a tile whose output wraps around that same history.
kernel void ink_prompt_residual(device const float4 *input [[buffer(0)]],
                                 device const float *taps [[buffer(1)]],
                                 device float4 *ring [[buffer(2)]],
                                 device float4 *hidden [[buffer(3)]],
                                 constant uint *p [[buffer(15)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 nt [[threads_per_threadgroup]]) {
  constexpr uint width = 2304 / 4, stride = 6656 / 4, rows = 16;
  const uint c = group.x * nt.x + tid, begin = group.y * rows;
  const uint pos = p[0], n = p[1], offset = p[2] / 4 + c;
  const auto at = [&](int row) -> bfloat4 {
    if (row >= 0) return bfloat4(input[uint(row) * width + c]);
    if (int(pos) + row < 0) return bfloat4(0.0bf);
    return bfloat4(ring[(uint(int(pos) + row) % 16) * stride + offset]);
  };
  const ShortConvolutionTaps<float4> weights(taps, c * 4);
  bfloat4 back3 = at(int(begin) - 3), back2 = at(int(begin) - 2), back1 = at(int(begin) - 1);
  for (uint row = begin; row < min(n, begin + rows); ++row) {
    const uint i = row * width + c;
    const bfloat4 own = bfloat4(input[i]);
    const float4 y = short_convolution_y(weights, float4(0), own, back1, back2, back3, 2.23606797749979f);
    const float4 sum = p[3] ? y : hidden[i] + y;
    hidden[i] = p[2] == 4352 ? float4(bfloat4(sum)) : sum;
    back3 = back2;
    back2 = back1;
    back1 = own;
  }
  if (begin == 0) {
#pragma unroll
    for (uint j = 1; j <= 3; ++j)
      ring[((pos + n - j) % 16) * stride + offset] = input[(n - j) * width + c];
  }
}

kernel void ink_convolve_residual(device const float *src [[buffer(0)]], device const float *taps [[buffer(1)]],
                                   device float *ring [[buffer(2)]], device float *hidden [[buffer(3)]],
                                   constant uint *paths [[buffer(14)]], constant uint *p [[buffer(15)]],
                                   uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  const uint c=group.x*32+lane, index=group.y*2304+c;
  const float y=ink_tap_sum(src,taps,float4(0),ring,paths,p[0],p[1],group.y,c,2304,p[2],2.23606797749979f);
  const float sum=p[3]?y:hidden[index]+y;
  // Mixer output is the FP32 residual consumed by the FFN. The next
  // application consumes the BF16 sum after the experts.
  hidden[index]=p[2]==4352 ? float(bfloat(sum)) : sum;
}

kernel void ink_scaled_queries(device float4 *q [[buffer(0)]], device float4 *r [[buffer(1)]],
                                device const float4 *qc [[buffer(2)]], device const float4 *rc [[buffer(3)]],
                                constant uint *paths [[buffer(14)]], constant uint *p [[buffer(15)]],
                                uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  const uint head=group.x, row=group.y*24+head;
  const float4 query=q[row*32+lane]*qc[head*32+lane];
  const float4 state=lane<4 ? r[row*4+lane]*rc[head*4+lane] : float4(0);
  const float2 squares=simd_sum(float2(dot(query,query),dot(state,state)));
  bfloat4 rounded=bfloat4(query*ink_clip(squares.x,22.627416997969522f));
  bfloat4 clipped=bfloat4(state*ink_clip(squares.y,8.f));
  if (p[1]) {
    const uint position=p[0]+ink_depth(paths,group.y);
    const float scale=1.0f+0.1f*precise::log(max(float(position+1)/8192.f,1.0f));
    rounded=bfloat4(float4(rounded)*scale);
    clipped=bfloat4(float4(clipped)*scale);
  }
  q[row*32+lane]=float4(rounded);
  if(lane<4)r[row*4+lane]=float4(clipped);
}
