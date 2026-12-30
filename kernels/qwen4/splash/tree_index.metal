// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 shared/block_indexer.metal (score_tree and
// select_tree). BQEngine has a single prompt, contiguous interleaved KV,
// and uses a chronological block list rather than a paged attention mask.
// See README.md and THIRD_PARTY_NOTICES.

namespace qwen_index {
struct TreeRange {
  uint start, rows, stride, words;
};

struct TreeScoreTile {
  alignas(16) bfloat k[kScoreBlocks * kDimension];
  alignas(16) float products[8 * kHeads * kScoreBlocks];
};

// One thread per possible (row, block) pair. Up to eight candidate
// inputs can finish at most two blocks, including an open prompt block.
inline void store_own(threadgroup const float *products, device float *scores, constant uint *paths,
                      constant TreeRange &p, uint tid) {
#pragma clang fp reassociate(off)
  const uint row = tid / 2, b = p.start / 4 + tid % 2;
  if (row >= p.rows || b >= (p.start + qwen_depth(paths, row) + 1) / 4)
    return;
  const uint key = qwen_ancestor(paths, row, b * 4 + 3 - p.start);
  const auto head = [&](uint h) { return max(products[(row * kHeads + h) * kScoreBlocks + key], 0.0f); };
  scores[row * p.stride + b] = (head(0) + head(1)) + (head(2) + head(3));
}

// The next attention kernel needs exactly 512 indices per sparse row.
// Walk the bitmap in order. Ties have already been broken by logical
// block index. The unfinished block is handled by attention itself.
template <uint Threads>
inline void tree_list(device const uint *bits, device uint *list, uint words, threadgroup uint *counts,
                      uint tid, uint lane, uint sg) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint per = (words + Threads - 1) / Threads;
  const uint first = tid * per, end = min(first + per, words);
  uint own = 0;
  for (uint w = first; w < end; ++w)
    own += popcount(bits[w]);
  const uint inclusive = simd_prefix_inclusive_sum(own);
  if (lane == 31)
    counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint offset = inclusive - own + radix_offset<Threads>(counts, lane, sg);
  for (uint w = first; w < end; ++w)
    for (uint left = bits[w]; left; left &= left - 1)
      list[offset++] = w * 32 + ctz(left);
}
} // namespace qwen_index

// One 8 x 4 query matrix is shared by all completed blocks. The final
// group handles every key produced by the tree, including sibling keys
// that complete the same logical block on different branches.
kernel void qwen_tree_scores(device bfloat *queries [[buffer(0)]], device const bfloat *kv [[buffer(1)]],
                             device float *scores [[buffer(2)]], constant uint *paths [[buffer(14)]],
                             constant qwen_index::TreeRange &p [[buffer(15)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint groups [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace qwen_index;
  threadgroup TreeScoreTile tile;
  const uint history = p.start / 4;
  if (group + 1 == groups) {
    for (uint i = tid; i < kScoreBlocks * kScoreChunks; i += kScoreThreads) {
      const uint row = i / kScoreChunks;
      uint4 data = 0;
      if (row < p.rows && (p.start + qwen_depth(paths, row)) % 4 == 3) {
        device const bfloat *key = kv + (p.start + row) * 1152 + 1024;
        data = reinterpret_cast<device const uint4 *>(key)[i % kScoreChunks];
      }
      reinterpret_cast<threadgroup uint4 *>(tile.k)[i] = data;
    }
    indexer_tile_products<8>(queries, tile.k, tile.products);
    store_own(tile.products, scores, paths, p, tid);
    return;
  }
  const uint tiles = (history + kScoreBlocks - 1) / kScoreBlocks;
  const uint per = (tiles + groups - 2) / (groups - 1);
  for (uint t = group * per; t < min(tiles, (group + 1) * per); ++t) {
    const uint b = t * kScoreBlocks;
    load_index(tile.k, kv, b, history, tid);
    indexer_tile_products<8>(queries, tile.k, tile.products);
    indexer_store_scores<8>(tile.products, scores, 0, p.rows, p.stride, b, history, tid);
  }
}

kernel void qwen_tree_select(device const float *scores [[buffer(0)]], device uint *masks [[buffer(1)]],
                             device uint *lists [[buffer(2)]], constant uint *paths [[buffer(14)]],
                             constant qwen_index::TreeRange &p [[buffer(15)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace qwen_index;
  const uint complete = (p.start + qwen_depth(paths, row) + 1) / 4;
  if (complete <= 512)
    return;
  threadgroup RadixSelectScratch scratch;
  device uint *bits = masks + row * p.words;
  radix_select_row<1024>(scores + row * p.stride, complete, p.words, bits, 512, false, scratch, tid, lane, sg);
  tree_list<1024>(bits, lists + row * 512, p.words, scratch.simd_counts, tid, lane, sg);
}
