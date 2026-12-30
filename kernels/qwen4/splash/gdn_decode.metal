// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, kernels/common/gdn_decode.h. See
// README.md and THIRD_PARTY_NOTICES. BQEngine uses the direct state update
// for every path, including siblings, so verify and serial decode agree.
// One threadgroup owns a value head (one matrix and its pending rows).
#pragma clang fp reassociate(off)

template <uint Steps> inline float2 gdn_row_pair(threadgroup const bfloat *row, uint step) {
  constexpr uint Columns = 128 / Steps;
  return float2(float(row[Columns * step]), float(row[Columns * step + 1]));
}

// Sums a row in eight parts that meet in pairs, then over the four lanes that share it: fewer parts round worse.
template <uint Steps>
inline float gdn_row_product(thread const float2 (&state)[Steps], threadgroup const bfloat *row) {
#pragma clang fp reassociate(off)
  constexpr uint Parts = Steps / 4;
  float2 parts[Parts] = {};
  for (uint step = 0; step < Steps; step += Parts)
#pragma clang loop unroll(full)
    for (uint i = 0; i < Parts; ++i)
      parts[i] = fma(state[step + i], gdn_row_pair<Steps>(row, step + i), parts[i]);
  float2 pairs;
  if constexpr (Parts == 4) {
    pairs = (parts[0] + parts[1]) + (parts[2] + parts[3]);
  } else {
    static_assert(Parts == 1, "a lane holds the four parts, or one");
    pairs = parts[0] + simd_shuffle_xor(parts[0], 2);
    pairs += simd_shuffle_xor(pairs, 4);
  }
  float value = pairs.x + pairs.y;
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}

// S = d S + b (v - d S k) k', k being the held key times `length`. The operations are fused and ordered as written, so
// that every kernel that folds or reads a state takes the same bits.
template <uint Steps>
inline void gdn_advance_row(thread float2 (&state)[Steps], threadgroup const bfloat *key, float value,
                            float decay, float length, float beta) {
#pragma clang fp reassociate(off)
  const float delta = fma(-decay * length, gdn_row_product(state, key), value) * (beta * length);
  for (uint step = 0; step < Steps; ++step)
    state[step] = fma(state[step], decay, gdn_row_pair<Steps>(key, step) * delta);
}

struct QwenDeltaRow {
  bfloat key[128], value[128];
  float decay, beta, length, query_length;
};
static_assert(sizeof(QwenDeltaRow) == 132 * 4, "GDN tape row size");
struct QwenDelta {
  QwenDeltaRow pending[8], step[8];
  bfloat queries[8][128], output[8][128];
};

static_assert(sizeof(QwenDelta) <= 16384, "GDN decode exceeds validation budget");

inline float qwen_conv(device const float *packed, device float *ring, device const float4 *weights,
                       constant uint *paths, uint start, uint row, uint channel, bool store) {
  const float4 w = float4(bfloat4(weights[channel]));
  const int depth = int(qwen_depth(paths, row));
  float total = 0.f;
#pragma clang loop unroll(full)
  for (int tap = 0; tap < 4; ++tap) {
    const int t = depth + tap - 3;
    const float x = t >= 0                ? packed[qwen_ancestor(paths, row, uint(t)) * 12288 + channel]
                    : int(start) + t >= 0 ? ring[((start + t) % BQ_RING) * 8192 + channel]
                                          : 0.f;
    total += w[tap] * x;
  }
  // The current verification has at most eight rows. None of its physical
  // slots can overlap the three older rows still read by another simdgroup.
  if (store)
    ring[((start + row) % BQ_RING) * 8192 + channel] = packed[row * 12288 + channel];
  return float(bfloat(qwen_silu(float(bfloat(total)))));
}

inline void qwen_advance(thread float2 (&state)[16], threadgroup const QwenDeltaRow &r, uint value_dim,
                         uint first) {
  gdn_advance_row(state, r.key + first, float(r.value[value_dim]), r.decay, r.length, r.beta);
}

kernel void qwen_gdn_decode(device const float *packed [[buffer(0)]], device const float *ba [[buffer(1)]],
                            device const float4 *conv [[buffer(2)]], device float *ring [[buffer(3)]],
                            device const float *a [[buffer(4)]], device const float *bias [[buffer(5)]],
                            device const float *norm [[buffer(6)]], device float *matrix [[buffer(7)]],
                            device bfloat *table [[buffer(8)]], constant uint *paths [[buffer(14)]],
                            constant uint *p [[buffer(15)]], uint head [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup QwenDelta sh;
  const uint start = p[0], rows = p[1], pending = p[2];
  device QwenDeltaRow *tape = (device QwenDeltaRow *)(matrix + 524288) + head * 8;
  // The previous acceptance is a bitmask of physical rows. Consume their
  // tape before this pass can overwrite it. The anchor is already folded.
  if (pending & (1u << sg)) {
    for (uint i = lane; i < 128; i += 32) {
      sh.pending[sg].key[i] = tape[sg].key[i];
      sh.pending[sg].value[i] = tape[sg].value[i];
    }
    if (!lane) {
      sh.pending[sg].decay = tape[sg].decay;
      sh.pending[sg].beta = tape[sg].beta;
      sh.pending[sg].length = tape[sg].length;
    }
  }
  if (rows && sg < 8) {
    // Idle groups participate in reductions using the last real input.
    const uint row = min(sg, rows - 1), key = head % 16;
    const bool writes = sg < rows;
    float q[4], k[4], q_sum = 0.f, k_sum = 0.f;
    for (uint g = 0; g < 4; ++g) {
      const uint d = g * 32 + lane;
      q[g] = qwen_conv(packed, ring, conv, paths, start, row, key * 128 + d, writes && head < 16);
      k[g] = qwen_conv(packed, ring, conv, paths, start, row, 2048 + key * 128 + d, writes && head < 16);
      const float v = qwen_conv(packed, ring, conv, paths, start, row, 4096 + head * 128 + d, writes);
      sh.step[sg].value[d] = bfloat(v);
      q_sum += simd_sum(q[g] * q[g]);
      k_sum += simd_sum(k[g] * k[g]);
    }
    const GdnLength ql = gdn_qk_scale(q_sum, true), kl = gdn_qk_scale(k_sum, false);
    for (uint g = 0; g < 4; ++g) {
      const uint d = g * 32 + lane;
      sh.step[sg].key[d] = bfloat(k[g] * kl.power);
      sh.queries[sg][d] = bfloat(q[g] * ql.power);
    }
    if (!lane) {
      const GdnGates gates = gdn_gates(ba + row * 64, bias, a, 0, 32, head);
      sh.step[sg].decay = gates.decay;
      sh.step[sg].beta = float(gates.beta);
      sh.step[sg].length = kl.rest;
      sh.step[sg].query_length = ql.rest;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (sg > 0 && sg < rows) {
    for (uint i = lane; i < 128; i += 32) {
      tape[sg].key[i] = sh.step[sg].key[i];
      tape[sg].value[i] = sh.step[sg].value[i];
    }
    if (!lane) {
      tape[sg].decay = sh.step[sg].decay;
      tape[sg].beta = sh.step[sg].beta;
      tape[sg].length = sh.step[sg].length;
    }
  }

  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  {
    const uint d = sg * 8 + at.fm;
    device float *cell = matrix + (head * 128 + d) * 128 + at.fn;
    float2 state[16];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      state[i] = start ? *((device const float2 *)(cell + i * 8)) : float2(0.f);
    for (uint mask = pending; mask; mask &= mask - 1)
      qwen_advance(state, sh.pending[ctz(mask)], d, at.fn);
    if (rows)
      qwen_advance(state, sh.step[0], d, at.fn);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      *((device float2 *)(cell + i * 8)) = state[i];
    for (uint row = 0; row < rows; ++row) {
      if (row) {
        const uint depth = qwen_depth(paths, row);
        if (paths[0] && qwen_ancestor(paths, row, depth - 1) != row - 1) {
          // A sibling starts from the same anchor, then follows only its
          // ancestors. Neither rejected states nor their roundoff leak in.
#pragma clang loop unroll(full)
          for (uint i = 0; i < 16; ++i)
            state[i] = *((device const float2 *)(cell + i * 8));
          for (uint t = 1; t < depth; ++t)
            qwen_advance(state, sh.step[qwen_ancestor(paths, row, t)], d, at.fn);
        }
        qwen_advance(state, sh.step[row], d, at.fn);
      }
      const float v = sh.step[row].query_length * gdn_row_product(state, sh.queries[row] + at.fn);
      if (!at.fn)
        sh.output[row][d] = bfloat(v);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    const uint base = sg * 12288 + 8192 + head * 128;
    float4 value, weight, z;
    for (uint g = 0; g < 4; ++g) {
      const uint d = g * 32 + lane;
      value[g] = float(sh.output[sg][d]);
      weight[g] = norm[d];
      z[g] = packed[base + d];
    }
    const bfloat4 gated = gdn_gated_norm(value, value, weight, z, true);
    for (uint g = 0; g < 4; ++g)
      qwen_table(table, head * 128 + g * 32 + lane, sg, gated[g]);
  }
}
