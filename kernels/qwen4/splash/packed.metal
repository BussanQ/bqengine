// SPDX-License-Identifier: Apache-2.0
// Qwen4's shared-input prefill projections, adapted from Splash 1.9.3
// shared/gguf_linear.metal. The weights stay in separate BQEngine planes.
// See README.md and THIRD_PARTY_NOTICES.

template <class F>
inline void qwen_prompt_group(device bfloat *x, device uchar *a, device uchar *b, device uchar *c,
                              device float *ya, device float *yb, device float *yc, constant uint *p,
                              uint group, uint size, uint lane, uint sg, threadgroup half *stage) {
  const uint whole = p[0], groups = size / ((p[2] + p[6] + p[10]) / 64);
  const uint2 at = row_group_walk(group, size, groups, 2);
  const uint first = min(whole, at.y) * 48 + (at.y - min(whole, at.y)) * 32;
  const uint column = at.x * 64;
  const uint segment = column >= p[2] + p[6] ? 2 : column >= p[2] ? 1 : 0;
  const uint local = column - (segment == 0 ? 0 : segment == 1 ? p[2] : p[2] + p[6]);
  constant uint *desc = p + 2 + 4 * segment;
  device uchar *w = segment == 0 ? a : segment == 1 ? b : c;
  device float *dest = segment == 0 ? ya : segment == 1 ? yb : yc;
  gguf_prefill_group<F>(at.y < whole, x + first * 2048, w, w + desc[1], w + desc[2], 2048, local, stage,
                        nullptr, lane, sg, [&](uint i, uint j, float value) {
                          if (first + i < p[1])
                            dest[(first + i) * desc[0] + local + j] = float(bfloat(value));
                        });
}

#define QW_PROMPT(F, NAME)                                                                                     \
  kernel void NAME(device bfloat *x [[buffer(0)]], device uchar *a [[buffer(1)]],                              \
                   device uchar *b [[buffer(2)]], device uchar *c [[buffer(3)]],                               \
                   device float *ya [[buffer(4)]], device float *yb [[buffer(5)]],                             \
                   device float *yc [[buffer(6)]], constant uint *p [[buffer(15)]],                            \
                   uint group [[threadgroup_position_in_grid]], uint size [[threadgroups_per_grid]],           \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {      \
    threadgroup half stage[kStagedStages];                                                                     \
    qwen_prompt_group<F>(x, a, b, c, ya, yb, yc, p, group, size, lane, sg, stage);                             \
  }
QW_PROMPT(FmtQ80, qwen_prompt_q80)
QW_PROMPT(FmtAF4G64, qwen_prompt_af4g64)
#undef QW_PROMPT
