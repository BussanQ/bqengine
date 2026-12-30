// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/abi/GDN.h,
// kernels/common/{gdn_primitives,gdn_solve}.h and kernels/prefill/gdn_blocks_alu.metal.
// BQEngine: separate QKVZ and beta/alpha tensors in GGUF value-head order,
// FP32 convolution ring and FP32 recurrent state. See README.md and THIRD_PARTY_NOTICES.
#pragma clang fp reassociate(off)
#define SPLASH_GDN_CONVOLUTION_TAPS 4u
#define SPLASH_GDN_QK_EPSILON 1e-6f
#define SPLASH_GDN_BLOCK_ROWS 16u
#define SPLASH_GDN_KEY_BLOCK_BYTES (2u * SPLASH_GDN_BLOCK_ROWS * 128u * 2u)
#define SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS 8u

// The same solution for the ALUs, which take fp32 operands whole.
struct GDNBlockSolutionAlu {
  float decays[2 * SPLASH_GDN_BLOCK_ROWS];
  float decay, decay_rest;
  uint32_t padding[2];
  // C, then Y, a row a residual's token: tiles (0, 0), (0, 1) and (1, 1) of 8 x 8.
  float tiles[2][3][8][8];
};

static_assert(sizeof(GDNBlockSolutionAlu) == 144 + 1536,
              "a GDN block's solution for the ALUs is the same size on both sides");

// The prompt's first three virtual rows come from the convolution ring.
// The final block repeats its last row for the masked matmul lanes.
struct GdnConvRows {
  device const float *packed, *ba, *ring;
  uint pos, tokens;
  float value(uint row, uint channel) const {
    if (row >= 3)
      return packed[min(row - 3, tokens - 1) * 12288 + channel];
    if (pos + row < 3)
      return 0.f;
    return ring[((pos + row - 3) % BQ_RING) * 8192 + channel];
  }
};

// The same of N consecutive tokens of a run, from `token` on: the same bits, widened.
template <uint N>
inline vec<float, N> gdn_conv_tokens(GdnConvRows rows, float4 weights, uint channel, uint token) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  float inputs[N + Taps - 1];
#pragma clang loop unroll(full)
  for (uint row = 0; row < N + Taps - 1; ++row)
    inputs[row] = rows.value(token + row, channel);
  vec<float, N> value = 0.0f;
#pragma clang loop unroll(full)
  for (uint tap = 0; tap < Taps; ++tap) {
    vec<float, N> taken;
#pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i)
      taken[i] = inputs[tap + i];
    value += taken * weights[tap];
  }
  value = vec<float, N>(vec<bfloat, N>(value));
  return vec<float, N>(vec<bfloat, N>((value / (1.f + fast::exp2(-1.44269504089f * value)))));
}

// What gives a key of 128 values of these squares length one, and a query 1 / sqrt(128). The epsilon joins the whole
// sum, not one of its parts, so that every kernel makes the same keys.
inline float gdn_qk_scale(float squares, bool query) {
#pragma clang fp reassociate(off)
  return rsqrt(squares + SPLASH_GDN_QK_EPSILON) * (query ? 0.08838834765f : 1.0f);
}

// That factor as a power of two and a rest in [1, 2). A query or a key is a bf16 vector times the factor: the kernels
// hold the vector times the power, which rounds nothing, and take the rest in fp32 together with the token's gates.
struct GdnLength {
  float power, rest;
  GdnLength(float scale) {
    const uint bits = as_type<uint>(scale);
    power = as_type<float>(bits & 0x7f800000u);
    rest = as_type<float>((bits & 0x007fffffu) | 0x3f800000u);
  }
};

// exp(rate softplus(x)). A rate of thousands, or a state kept over thousands of tokens, takes a softplus near zero to
// its last bits, so log(1 + e) is corrected for what 1 + e rounds off.
inline float gdn_decay(float x, float rate) {
#pragma clang fp reassociate(off)
  const float e = precise::exp(-abs(x)), u = 1.0f + e,
              log1p = u == 1.0f ? e : precise::log(u) * (e / (u - 1.0f));
  return precise::exp(rate * (max(x, 0.0f) + log1p));
}

// beta = sigmoid(b), decay = exp(a_scale * softplus(a + dt_bias)).
struct GdnGates {
  bfloat beta;
  float decay;
};

inline GdnGates gdn_gates(device const float *packed_row, device const float *dt_bias,
                          device const float *a_scale, uint b_offset, uint a_offset, uint head) {
  float b = float(packed_row[b_offset + head]);
  GdnGates gates;
  gates.beta = bfloat(qwen_sigmoid(b));
  gates.decay = gdn_decay(float(packed_row[a_offset + head]) + float(bfloat(dt_bias[head])), a_scale[head]);
  return gates;
}

// Where value head `head` lies in the GDN output. `tiled` is llama.cpp's GGUF order, which puts value head j of every
// key head next to each other.
template <uint KeyHeads, uint ValueHeads> inline uint gdn_output_head(uint head, bool tiled) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  return tiled ? (head % HeadsPerKey) * KeyHeads + head / HeadsPerKey : head;
}
template <uint KeyHeads, uint ValueHeads> inline uint gdn_value_head(uint output, bool tiled) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  return tiled ? output % KeyHeads * HeadsPerKey + output / KeyHeads : output;
}

// The gated RMSNorm of a value head's 128 dimensions by one simdgroup, four a lane in any split. `column` holds the
// lane's dimensions lane + 32 i, so that prompt and decode sum the squares in one order. Qwen3.5 gates by silu(z), the
// Qwen4 architecture by sigmoid(z).
inline bfloat4 gdn_gated_norm(float4 column, float4 value, float4 weight, float4 z, bool sigmoid_gate) {
#pragma clang fp reassociate(off)
  const float4 squares = simd_sum(column * column);
  const float inverse = rsqrt((((0.0f + squares.x) + squares.y) + squares.z + squares.w) / 128 + 1e-6f);
  const bfloat4 normalized = bfloat4((value * inverse) * weight);
  return bfloat4((float4(normalized) * (sigmoid_gate ? float4(1.0f) : z)) /
                 (1.0f + fast::exp2(-1.44269504089f * z)));
}

// Solves a prompt's GDN layer in blocks. A Path gives the products and the solution's form. Includers must set
// `#pragma clang fp reassociate(off)`, which the decays' product needs to keep what it rounds off.

constant constexpr uint kGdnBlockRows = SPLASH_GDN_BLOCK_ROWS;
constant constexpr ushort kGdnTileRows = 8, kGdnPrepareSimdgroups = 4;
static_assert(kGdnBlockRows == 2 * kGdnTileRows, "a block's coefficients are solved in two tiles of rows");

// A block's products: [0][t][s] is k_t . k_s, [1][t][s] q_t . k_s, of the keys and queries as they are held.
using GdnBlockProducts = float4[2][kGdnBlockRows][kGdnBlockRows / 4];

// What the held keys, [0], and queries, [1], leave of their lengths.
using GdnBlockLengths = float4[2][kGdnBlockRows / 4];

// Of a value head: the products weighted by the decays between their tokens, the inverses of the triangle's two
// diagonal tiles, a column a row, and each token's decay to the block's end times its key's length.
struct GdnSolveScratch {
  float4 weighted[2][kGdnBlockRows][kGdnBlockRows / 4];
  float4 inverse[2][kGdnTileRows][kGdnTileRows / 4];
  float ends[kGdnBlockRows];
};

// A lane's share of the transpose of a lower triangular matrix of a block's tokens: tile_mn has the residuals of
// tokens 8m on in its rows, tokens 8n on in its columns.
struct GdnTiles {
  float2 tile00, tile01, tile11;
};

// The updates are U r, U = [U11 0; -U22 W21 U11  U22] the inverse of 1 / beta + W, W the decayed k_t . k_s, s < t: by
// substitution U11 and U22, which divides by no beta. C is U decayed to the block's end, Y the decayed q_t . k_s by U.
template <class Path>
inline void gdn_solve_head(threadgroup const GdnBlockProducts &products,
                           threadgroup const GdnBlockLengths &lengths, float2 gates,
                           threadgroup GdnSolveScratch &scratch, device typename Path::Solution &solution,
                           ushort lane) {
  constexpr ushort Block = kGdnBlockRows, Tile = kGdnTileRows;
  const auto length = [&](ushort part, ushort t) {
    return reinterpret_cast<threadgroup const float *>(lengths[part])[t];
  };
  float reached = 1.0f, rest = 0.0f;
#pragma clang loop unroll(full)
  for (ushort t = 0; t < Block; ++t) {
    const float d = simd_broadcast(gates.x, t);
    const float product = reached * d, error = fma(rest, d, fma(reached, d, -product));
    reached = product + error;
    rest = error - (reached - product);
    if (lane == t) {
      device float *decays = solution.decays + t / 4 * 8 + t % 4;
      decays[0] = reached * length(0, t);
      decays[4] = reached * length(1, t);
    }
  }
  if (lane == 0) {
    solution.decay = reached;
    solution.decay_rest = rest;
  }

  const ushort part = lane / Block, row = lane % Block;
  float since = 1.0f, end = 1.0f;
#pragma clang loop unroll(full)
  for (short quad = Block / 4 - 1; quad >= 0; --quad) {
    float4 weights = products[part][row][quad] * (length(part, row) * lengths[0][quad]), ends;
#pragma clang loop unroll(full)
    for (short i = 3; i >= 0; --i) {
      const ushort s = 4 * quad + i;
      const float d = simd_broadcast(gates.x, s);
      weights[i] = s <= row ? weights[i] * since : 0.0f;
      since = s <= row ? since * d : since;
      ends[i] = end;
      end *= d;
    }
    scratch.weighted[part][row][quad] = weights;
    if (lane == 0)
      *reinterpret_cast<threadgroup float4 *>(scratch.ends + 4 * quad) = ends * lengths[0][quad];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Column `column` of the inverse of diagonal tile `tile`.
  const ushort tile = lane / Tile % 2, column = lane % Tile;
  float4 low = 0.0f, high = 0.0f;
#pragma clang loop unroll(full)
  for (ushort t = 0; t < Tile; ++t) {
    threadgroup const float4 *w = scratch.weighted[0][Tile * tile + t] + 2 * tile;
    float memory = t ? dot(w[0], low) : 0.0f;
    if (t > 4)
      memory += dot(w[1], high);
    const float update =
        simd_shuffle(gates.y, ushort(Tile * tile + t)) * ((column == t ? 1.0f : 0.0f) - memory);
    if (t < 4)
      low[t] = update;
    else
      high[t - 4] = update;
  }
  if (lane < 2 * Tile) {
    scratch.inverse[tile][column][0] = low;
    scratch.inverse[tile][column][1] = high;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // The transposes of the tiles, whose products come in the other order.
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const auto weighted = [&](ushort part, ushort n, ushort m) {
    const auto element = [&](ushort t) {
      return reinterpret_cast<threadgroup const float *>(
          scratch.weighted[part][Tile * n + t])[Tile * m + at.fm];
    };
    return float2(element(at.fn), element(at.fn + 1));
  };
  const auto inverse = [&](ushort tile) {
    return *reinterpret_cast<threadgroup const float2 *>(
        reinterpret_cast<threadgroup const float *>(scratch.inverse[tile][at.fm]) + at.fn);
  };
  GdnTiles updates{inverse(0), 0.0f, inverse(1)}, outputs{0.0f, 0.0f, 0.0f};
  float2 between = 0.0f;
  sgmatrix::mma_acc<float>(between, weighted(0, 1, 0), updates.tile11);
  sgmatrix::mma_acc<float>(updates.tile01, -updates.tile00, between);
  sgmatrix::mma_acc<float>(outputs.tile00, updates.tile00, weighted(1, 0, 0));
  sgmatrix::mma_acc<float>(outputs.tile11, updates.tile11, weighted(1, 1, 1));
  sgmatrix::mma_acc<float>(outputs.tile01, updates.tile00, weighted(1, 1, 0));
  sgmatrix::mma_acc<float>(outputs.tile01, updates.tile01, weighted(1, 1, 1));
  threadgroup const float2 *ends = reinterpret_cast<threadgroup const float2 *>(scratch.ends + at.fn);
  updates.tile00 *= ends[0];
  updates.tile01 *= ends[Tile / 2];
  updates.tile11 *= ends[Tile / 2];
  Path::store(updates, outputs, solution, at);
}

// Block group.y of key head group.x. The squares add up in prefill_gdn_prepare's order, so that the keys are the same
// bits. The host saves the final three convolution rows after the scan.
template <uint KeyHeads, uint ValueHeads, class Path>
inline void gdn_prepare_block(GdnConvRows rows, device const float *conv_weights, device bfloat *blocks,
                              device const float *a_scale, device const float *dt_bias,
                              device typename Path::Solution *solutions, threadgroup bfloat *keys,
                              threadgroup GdnBlockProducts &products, threadgroup GdnBlockLengths &lengths,
                              threadgroup GdnSolveScratch *scratch, uint2 group, ushort simd_group,
                              ushort lane) {
  constexpr uint HeadDim = 128, HeadsPerKey = ValueHeads / KeyHeads, KeyWidth = KeyHeads * HeadDim;

  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS, Tokens = kGdnBlockRows / kGdnPrepareSimdgroups;
  static_assert(HeadsPerKey <= kGdnPrepareSimdgroups, "a simdgroup solves a value head");
  const uint key_head = group.x, first = group.y * kGdnBlockRows, head = key_head * HeadsPerKey + simd_group;
  device bfloat *block = blocks + (ulong(group.y) * KeyHeads + key_head) * (SPLASH_GDN_KEY_BLOCK_BYTES / 2);
  const bool solves = simd_group < HeadsPerKey;
  // (decay, beta) of token `lane`: past the run's last one none decays or writes.
  float2 gates(1.0f, 0.0f);
  if (solves && lane < kGdnBlockRows && first + lane < rows.tokens) {
    const GdnGates of = gdn_gates(rows.ba + ulong(first + lane) * 64, dt_bias, a_scale, 0, 32,
                                  gdn_output_head<KeyHeads, ValueHeads>(head, true));
    gates = float2(of.decay, float(of.beta));
  }
  const uint start = simd_group * Tokens;
#pragma clang loop unroll(full)
  for (uint part = 0; part < 2; ++part) {
    // The packed rows hold the queries' channels before the keys'.
    const uint channel = (part ? 0 : KeyWidth) + key_head * HeadDim + lane;
    // values[i][t] is of token t and column lane + 32 i, a channel at a time: under shader validation macOS 26
    // miscompiles the weights of four side by side.
    float4 values[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      const float4 weights =
          float4(bfloat4(*reinterpret_cast<device const float4 *>(conv_weights + (channel + 32 * i) * Taps)));
      values[i] = gdn_conv_tokens<Tokens>(rows, weights, channel + 32 * i, first + start);
    }
#pragma clang loop unroll(full)
    for (uint t = 0; t < Tokens; ++t) {
      const float4 value(values[0][t], values[1][t], values[2][t], values[3][t]),
          sums = simd_sum(value * value);
      const GdnLength length = gdn_qk_scale(sums.x + sums.y + sums.z + sums.w, part);
      bfloat4 held = bfloat4(value * length.power);
      if (first + start + t >= rows.tokens)
        held = bfloat4(bfloat(0.0f));
      if (lane == 0)
        reinterpret_cast<threadgroup float *>(lengths[part])[start + t] = length.rest;
      const uint at = (part * kGdnBlockRows + start + t) * HeadDim + lane;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i)
        block[at + 32 * i] = keys[at + 32 * i] = held[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Path::products(keys, products, simd_group, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (solves)
    gdn_solve_head<Path>(products, lengths, gates, scratch[simd_group], solutions[group.y * ValueHeads + head],
                         lane);
}

// The decay to a block's end, with what it and the blocks before it (`carry`) rounded off, and what it leaves for the
// next block to carry. Both scans must take it from here, so that they carry their decays alike.
struct GdnBlockDecay {
  float decay, carry;
};
template <class Solution> inline GdnBlockDecay gdn_block_decay(device const Solution &solution, float carry) {
  const float end = solution.decay, rest = solution.decay_rest + carry * end, decayed = end + rest;
  return {decayed, decayed > 0.0f ? (rest - (decayed - end)) / decayed : 0.0f};
}
// A simdgroup multiplies eight tokens' keys or queries by the keys.
struct GdnAlus {
  using Solution = GDNBlockSolutionAlu;

  static void products(threadgroup const bfloat *keys, threadgroup GdnBlockProducts &products,
                       ushort simd_group, ushort lane) {
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
    const ushort part = simd_group / 2, n = simd_group % 2;
    threadgroup const bfloat *rows = keys + (part * kGdnBlockRows + n * kGdnTileRows + at.fm) * 128 + at.fn;
    float2 sums[2] = {};
#pragma clang loop unroll(full)
    for (ushort column = 0; column < 128; column += 8) {
      const float2 left = float2(*reinterpret_cast<threadgroup const bfloat2 *>(rows + column));
#pragma clang loop unroll(full)
      for (ushort m = 0; m < 2; ++m) {
        threadgroup const bfloat *right = keys + (m * kGdnTileRows + at.fn) * 128 + column + at.fm;
        sgmatrix::mma_acc<float>(sums[m], left, float2(float(right[0]), float(right[128])));
      }
    }
#pragma clang loop unroll(full)
    for (ushort m = 0; m < 2; ++m)
      *reinterpret_cast<threadgroup float2 *>(
          reinterpret_cast<threadgroup float *>(products[part][n * kGdnTileRows + at.fm]) + m * kGdnTileRows +
          at.fn) = sums[m];
  }

  static void store(GdnTiles updates, GdnTiles outputs, device Solution &solution, sgmatrix::Lane at) {
    const auto put = [&](ushort part, ushort tile, float2 value) {
      *reinterpret_cast<device float2 *>(&solution.tiles[part][tile][at.fm][at.fn]) = value;
    };
    put(0, 0, updates.tile00);
    put(0, 1, updates.tile01);
    put(0, 2, updates.tile11);
    put(1, 0, outputs.tile00);
    put(1, 1, outputs.tile01);
    put(1, 2, outputs.tile11);
  }
};

kernel void qwen_gdn_prepare(device const float *packed [[buffer(0)]], device const float *ba [[buffer(1)]],
                             device const float *conv [[buffer(2)]], device const float *ring [[buffer(3)]],
                             device const float *a [[buffer(4)]], device const float *bias [[buffer(5)]],
                             device bfloat *blocks [[buffer(6)]],
                             device GDNBlockSolutionAlu *solves [[buffer(7)]], constant uint *p [[buffer(15)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat keys[SPLASH_GDN_KEY_BLOCK_BYTES / 2];
  threadgroup GdnBlockProducts products;
  threadgroup GdnBlockLengths lengths;
  threadgroup GdnSolveScratch scratch[2];
  gdn_prepare_block<16, 32, GdnAlus>({packed, ba, ring, p[0], p[1]}, conv, blocks, a, bias, solves, keys,
                                     products, lengths, scratch, group, sg, lane);
}

// A simdgroup carries its rows of a head's state through the whole chunk in registers and meets no barrier.
// Each lane holds row fm, columns fn and fn + 1 of every 8 x 8 block. `block` and `solutions` are the head's first.
template <uint KeyHeads, uint ValueHeads, class State>
inline void gdn_scan_blocks_alu(bool resume, GdnConvRows rows, device const float *conv_weights,
                                device const bfloat *block, device const GDNBlockSolutionAlu *solutions,
                                device const State *state_in, device State *state_out, device bfloat *output,
                                uint value_head, uint first_row, uint lane) {
  constexpr uint HeadDim = 128, ValueWidth = ValueHeads * HeadDim, Steps = HeadDim / 8;
  static_assert(SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS == 8,
                "a simdgroup's state rows are an 8 x 8 matrix's rows");
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint value_row = value_head * HeadDim + first_row + at.fm, channel = 2 * KeyHeads * HeadDim + value_row;
  const float4 weights = float4(
      bfloat4(*reinterpret_cast<device const float4 *>(conv_weights + channel * SPLASH_GDN_CONVOLUTION_TAPS)));
  const ulong cell = ulong(value_row) * HeadDim + at.fn;
  float2 state[Steps];
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    state[step] = rows.pos == 0
                      ? float2(0.f)
                      : float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + cell + 8 * step));
  // A checkpoint can split a command at any row. Keep the low bits
  // of the decay product with the state until the next full command.
  const uint correction = 524288 + value_head * 16 + first_row / 8;
  const float saved = resume && !lane ? state_in[correction] : 0.f;
  float carry = simd_broadcast_first(saved);
  for (uint first = 0; first < rows.tokens;
       first += kGdnBlockRows, block += KeyHeads * (SPLASH_GDN_KEY_BLOCK_BYTES / 2), solutions += ValueHeads) {
    if (first + kGdnBlockRows > rows.tokens && rows.pos + first > 0) {
      device State *prior = state_out + 524288 + 512;
#pragma clang loop unroll(full)
      for (uint step = 0; step < Steps; ++step)
        *reinterpret_cast<device vec<State, 2> *>(prior + cell + 8 * step) = vec<State, 2>(state[step]);
      if (!lane)
        prior[correction] = carry;
    }
    // [M | O] = S [K Q]': sums[n] tokens 8 (n % 2) on of M (n < 2) or O.
    float2 sums[4] = {};
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step)
#pragma clang loop unroll(full)
      for (uint n = 0; n < 4; ++n) {
        device const bfloat *right = block + (8 * n + at.fn) * HeadDim + 8 * step + at.fm;
        sgmatrix::mma_acc<float>(sums[n], state[step], float2(float(right[0]), float(right[HeadDim])));
      }
    // R = V - A M, then U = R C and O1 = A O + R Y, tile (m, n) of either
    // triangle the residuals of tokens 8m on by the tokens 8n on.
    float2 residual[2], updates[2] = {}, outputs[2];
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n) {
      device const float *decays = solutions->decays + 16 * n + at.fn / 4 * 8 + at.fn % 4;
      const float2 key_decay = *reinterpret_cast<device const float2 *>(decays),
                   query_decay = *reinterpret_cast<device const float2 *>(decays + 4);
      residual[n] = fma(-key_decay, sums[n], gdn_conv_tokens<2>(rows, weights, channel, first + 8 * n + at.fn));
      outputs[n] = query_decay * sums[2 + n];
    }
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n)
#pragma clang loop unroll(full)
      for (uint m = 0; m <= n; ++m) {
        const auto coefficients = [&](uint part) {
          return *reinterpret_cast<device const float2 *>(&solutions->tiles[part][n + m][at.fm][at.fn]);
        };
        sgmatrix::mma_acc<float>(updates[n], residual[m], coefficients(0));
        sgmatrix::mma_acc<float>(outputs[n], residual[m], coefficients(1));
      }
#pragma clang loop unroll(full)
    for (uint token = 0; token < 4; ++token) {
      const uint row = first + 8 * (token / 2) + at.fn + token % 2;
      if (row < rows.tokens)
        output[ulong(row) * ValueWidth + value_row] = bfloat(outputs[token / 2][token % 2]);
    }
    // S = A S + U K, A with what it rounds off. The updates are summed first, so that the state rounds once a block.
    const GdnBlockDecay block_decay = gdn_block_decay(*solutions, carry);
    const float decayed = block_decay.decay;
    carry = block_decay.carry;
    device const bfloat *low = block + at.fm * HeadDim + at.fn, *high = low + 8 * HeadDim;
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step) {
      float2 sum = 0.0f;
      sgmatrix::mma_acc<float>(sum, updates[0],
                               float2(*reinterpret_cast<device const bfloat2 *>(low + 8 * step)));
      sgmatrix::mma_acc<float>(sum, updates[1],
                               float2(*reinterpret_cast<device const bfloat2 *>(high + 8 * step)));
      state[step] = fma(state[step], decayed, sum);
    }
  }
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    *reinterpret_cast<device vec<State, 2> *>(state_out + cell + 8 * step) = vec<State, 2>(state[step]);
  if (!lane)
    state_out[correction] = carry;
}

// Value heads alternate across the 16 key heads in the GGUF, but the
// coefficient matrices of a solve group both values of the same key.
kernel void qwen_gdn_scan(device const float *packed [[buffer(0)]], device const float *conv [[buffer(1)]],
                          device const float *ring [[buffer(2)]], device const bfloat *blocks [[buffer(3)]],
                          device const GDNBlockSolutionAlu *solves [[buffer(4)]],
                          device float *state [[buffer(5)]], device bfloat *output [[buffer(6)]],
                          constant uint *p [[buffer(15)]], uint group [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint groups [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint step = group * groups + sg, head = step / 16, key = head % 16;
  gdn_scan_blocks_alu<16, 32, float>(p[3] != 0, {packed, nullptr, ring, p[0], p[1]}, conv,
                                     blocks + key * (SPLASH_GDN_KEY_BLOCK_BYTES / 2),
                                     solves + gdn_value_head<16, 32>(head, true), state + p[2] * (524288 + 512),
                                     state, output, head, (step % 16) * 8, lane);
}

kernel void qwen_gdn_gate(device const bfloat *values [[buffer(0)]], device const float *packed [[buffer(1)]],
                          device const float4 *weight [[buffer(2)]], device bfloat4 *output [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint at = group.y * 4096 + group.x * 128;
  const auto v = values + at;
  const auto z = reinterpret_cast<device const float4 *>(packed + group.y * 12288 + 8192 + group.x * 128);
  output[at / 4 + lane] =
      gdn_gated_norm(float4(v[lane], v[32 + lane], v[64 + lane], v[96 + lane]),
                     float4(reinterpret_cast<device const bfloat4 *>(v)[lane]), weight[lane], z[lane], true);
}
