// SPDX-License-Identifier: Apache-2.0
// Derived from incoai/splash 1.9.3, model/{DFlashDraft,QwenHybridLayout},
// ops/DraftSelector.hpp and the shared GGUF register kernel. BQEngine
// addresses the two ranges directly in the target's existing Q6_K planes.
// The full target head is independent of this draft-only shortcut.

// Parameters: number of live rows, compact row stride, leading tokens,
// gap, second and metadata plane offsets. The gap is tile-aligned in all
// supported vocabularies. The non-speculative target never uses this kernel.
kernel void qwen_draft_vocab(device uchar *w [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                             device const float *sums [[buffer(2)]], device float *logits [[buffer(3)]],
                             constant uint *p [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  using F = FmtQ6K;
  threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>];
  const uint omitted = group.x * GGUF_TILE_COLUMNS >= p[2] ? p[3] : 0;
  const uint groups = omitted * (2048 / 32);
  gguf_sg::decode<F, 1>(table, sums, w + groups * F::P0, w + p[4] + groups * F::P1,
                        w + p[5] + groups / F::MetaGroups * F::MetaBytes, logits, nullptr, nullptr,
                        GgufDecodeParams{2048, 1, p[1], 0, p[0]}, group, tid, sg, lane, nullptr, coefs,
                        nullptr);
}

// Ranking preserves ID order. Restore full IDs before looking up either
// transition codebook or deriving the shared sampling noise.
kernel void qwen_draft_ids(device uint2 *top [[buffer(0)]], constant uint *p [[buffer(15)]],
                           uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (lane >= 16)
    return;
  device uint2 &v = top[row * 16 + lane];
  if (v.x >= p[2] && v.x < p[1])
    v.x += p[3];
}
