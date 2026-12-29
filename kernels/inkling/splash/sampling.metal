// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/decode/sampling.metal
// and runtime/metal/abi/Sampling.h. BQEngine changes: one lane, unfiltered
// full vocabulary, original target logits and in-place 16 x 16 transitions.
// See README.md and THIRD_PARTY_NOTICES.

#define SPLASH_NOISE_STRIDE 0x9e3779b97f4a7c15ul
inline ulong noise_hash(ulong value) {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

// The standard exponential of `token` under `key`: -log(1 - u), whose small values, the likely draws', keep u's bits.
inline float noise_exponential(ulong key, uint token) {
  const uint bits = uint(noise_hash(key ^ 0xd1b54a32d192ed03ul * (ulong(token) + 1)) >> 32);
  const float u = (float(bits) + 0.5f) * 0x1p-32f;
  return u < 0x1p-10f ? u + 0.5f * u * u : -log(max(1.0f - u, 0x1p-25f));
}

// A row's key depends only on its absolute position, including on siblings.
// Shards see the full-vocabulary maximum, so even a very low temperature
// leaves a weight of one at the maximum. Ties go to the smaller token.
inline uint2 ink_winner(uint token, float weight) {
  const float best = simd_max(weight);
  const uint id = simd_min(weight == best ? token : ~0u);
  return uint2(id, as_type<uint>(best));
}

kernel void ink_race_partial(device const float *logits [[buffer(0)]], device const uint2 *top [[buffer(1)]],
                              device uint2 *partials [[buffer(2)]], constant uint *p [[buffer(15)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y, vocab = p[3];
  const float peak = as_type<float>(top[row].y), temperature = as_type<float>(p[2]);
  const ulong key = noise_hash(as_type<ulong>(uint2(p[0], p[1])) + SPLASH_NOISE_STRIDE * p[4 + row]);
  uint token = ~0u;
  float best = -INFINITY;
  for (uint i = group.x * 256 + lane; i < min(vocab, (group.x + 1) * 256); i += 32) {
    const float weight = exp((logits[row * vocab + i] - peak) / temperature) / noise_exponential(key, i);
    if (weight > best) {
      best = weight;
      token = i;
    }
  }
  const uint2 winner = ink_winner(token, best);
  if (!lane) partials[row * ((vocab + 255) / 256) + group.x] = winner;
}

kernel void ink_race_pick(device const float *logits [[buffer(0)]], device const uint2 *partials [[buffer(1)]],
                          device uint2 *pairs [[buffer(2)]], constant uint *p [[buffer(15)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y, vocab = p[0], count = (vocab + 255) / 256;
  uint token = ~0u;
  float best = -INFINITY;
  for (uint i = lane; i < count; i += 32) {
    const uint2 pair = partials[row * count + i];
    const float weight = as_type<float>(pair.y);
    if (weight > best || (weight == best && pair.x < token)) {
      best = weight;
      token = pair.x;
    }
  }
  const uint id = ink_winner(token, best).x;
  if (!lane) pairs[row] = uint2(id, as_type<uint>(id < vocab ? logits[row * vocab + id] : NAN));
}

// Give a candidate half the target's noise. The score has already received
// the predecessor correction and softcap. Subtracting a common maximum
// avoids overflowing a row at very low temperature.
kernel void ink_tree_noise(device const uint2 *top [[buffer(0)]], device float *scores [[buffer(1)]],
                           constant uint *p [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint position = group.y, slot = lane % 16;
  const uint id = top[position * 16 + slot].x;
  const uint i = position * 256 + group.x * 16 + slot;
  const float value = scores[i], peak = simd_max(value);
  const ulong key = noise_hash(as_type<ulong>(uint2(p[0], p[1])) + SPLASH_NOISE_STRIDE * (p[3] + position));
  if (lane < 16)
    scores[i] = max(-1.0e6f, (value - peak) / as_type<float>(p[2])) - 0.5f * log(noise_exponential(key, id));
}
