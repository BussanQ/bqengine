// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/{abi/RelativeAttention.h,
// kernels/common/{relative_attention_part,chunk_softmax,matmul_lanes}.h}.
// BQEngine changes: BF16 ring addressing, canonical branches, strided V
// tiles, per-phase scratch sizes and deterministic history partitions.
// See README.md and THIRD_PARTY_NOTICES.

#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
constant constexpr uint SplashKvPageTokens = 32;
#define SPLASH_RELATIVE_ATTENTION_KV_HEADS 8u
#define SPLASH_RELATIVE_ATTENTION_HEAD_DIM 128u
#define SPLASH_RELATIVE_ATTENTION_GROUP 3u
#define SPLASH_RELATIVE_ATTENTION_QUERY_HEADS (SPLASH_RELATIVE_ATTENTION_GROUP * SPLASH_RELATIVE_ATTENTION_KV_HEADS)

// A key at backward distance d below the extent adds states . bias[d] to its score, a key past it nothing; the
// table is [distance][state].
#define SPLASH_RELATIVE_ATTENTION_STATES 16u
#define SPLASH_RELATIVE_ATTENTION_EXTENT 1024u
#define SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR 8192.0f

// The table's bf16 rows: entry e is distance TABLE_TOP - e, between TABLE_PAD rows of zeros; then as many rows of
// what bf16 left of each value.
#define SPLASH_RELATIVE_ATTENTION_TABLE_PAD 64u
#define SPLASH_RELATIVE_ATTENTION_TABLE_TOP \
  (SPLASH_RELATIVE_ATTENTION_EXTENT - 1u + SPLASH_RELATIVE_ATTENTION_TABLE_PAD)
#define SPLASH_RELATIVE_ATTENTION_TABLE_ROWS \
  (SPLASH_RELATIVE_ATTENTION_EXTENT + 2u * SPLASH_RELATIVE_ATTENTION_TABLE_PAD)

// Rows of a KV head's query heads run fused, in parts of this many, a threadgroup for each split of the history.

#define SPLASH_RELATIVE_ATTENTION_PART_ROWS 32u
#define SPLASH_RELATIVE_ATTENTION_SPLITS 32u
// Scores are in powers of two, times SplashLog2E. A row's weights are 2^(score - reference) in FP16; its
// reference sets the largest weight of its first step at 2^SplashChunkHead.
constant constexpr float SplashLog2E = 1.44269504088896f;
constant constexpr float SplashChunkHead = 4.0f;
// The weight a row's reference is raised at: the most that eight tokens of a lane may sum to.
constant constexpr float SplashChunkMostWeight = 0x1p15f;
// The least a value scale counts as, so that a token of zero values weighs its row's sum, not its reference, and
// weights that overflow fp32 raise the reference even where every value is zero.
constant constexpr float SplashChunkLeastValueScale = 0x1p-40f;
// Apple9. Its lanes hold no runs of four inputs, so its tiles stage their operands in threadgroup memory.
struct MatmulLanePairs {
  static constexpr constant ushort Run = 2, Stride = 8;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 4 + (lane & 1) * 2, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) { return r * 2 * runs + run * 2; }
  static constexpr ushort elements(ushort rows, ushort runs) { return rows * 2 * runs; }
};
// Over the four lanes that hold a row's elements, which differ in bits 0 and 3 in either layout.
template <class Value> inline Value matmul_row_sum(Value value) {
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}
template <class Value> inline Value matmul_row_max(Value value) {
  value = max(value, simd_shuffle_xor(value, 1));
  return max(value, simd_shuffle_xor(value, 8));
}
constant constexpr ushort SplashRelativeGroup = SPLASH_RELATIVE_ATTENTION_GROUP;
constant constexpr ushort SplashRelativeKvHeads = SPLASH_RELATIVE_ATTENTION_KV_HEADS;
constant constexpr ushort SplashRelativeHeadDim = SPLASH_RELATIVE_ATTENTION_HEAD_DIM;
constant constexpr ushort SplashRelativeQueryHeads = SPLASH_RELATIVE_ATTENTION_QUERY_HEADS;
constant constexpr ushort SplashRelativeSimdgroups = SplashRelativeHeadDim / 32;
// A token past every position a sequence reaches.
constant constexpr uint SplashRelativeUnseen = 1u << 30;
#define RELATIVE_INLINE __attribute__((always_inline))
// A prompt tile holds 32 fused queries over two pages. Verification holds
// at most 8 tokens x 3 queries over four pages. Its bias band needs only
// seven extra distances, rounded to a multiple of the eight-column stride.
template <bool Prompt, bool Tree> struct RelativeAttentionScratch {
  static constexpr constant ushort Rows = Prompt ? SPLASH_RELATIVE_ATTENTION_PART_ROWS : 24;
  static constexpr constant ushort PageRows = Rows * (Prompt ? 2 : 4);
  static constexpr constant ushort Span = Prompt ? 48 : 40;
  static_assert(Rows <= 32, "the raised rows are a word's bits");
  alignas(16) bfloat queries[Rows * SplashRelativeHeadDim];
  alignas(16) bfloat states[Rows * SPLASH_RELATIVE_ATTENTION_STATES];
  alignas(16) half weights[PageRows * Span];
  float scales[Rows];
  float references[Rows];
  float totals[Rows];
  float reduced[PageRows];
  float candidate[Tree ? Rows * 8 : 1];
  atomic_uint raised;
  uint arrival;
};


// first is a fused physical query row, position is its logical token index.
// A branch replaces only the one or two 32-token pages touched by the tree.
struct RelativeAttentionPart {
  uint position;
  uint first;
  uint active;
  uint page_capacity;
  uint replace_page;
  uint tail_offset;
  constant uint *ancestors;
  uint least() const {return position;}
  uint end() const {return position+(first%3+active+2)/3;}
  uint token(uint fused) const {return position+(first%3+min(fused,active-1))/3;}
  device bfloat *address(device bfloat *ring,device bfloat *tail,uint page) const {
    if(page>=replace_page)return tail+tail_offset+(page-replace_page)*32*2048;
    return ring+(page%page_capacity)*32*2048;
  }
};
struct RelativeAttentionRowPlace {uint first, position, mask;};
// Partials [split][fused row][dimension] and statistics [split][fused row][reference, sum], Scratch::Rows rows a
// split; the last split to arrive combines them. Long histories interleave stripes across at most 32 splits.
struct RelativeAttentionSplits {
  device coherent(device) float *partials;
  device coherent(device) float *statistics;
  device atomic_uint *counter;
  uint split;
  uint count;
};
// Scores a part's rows over pages [page_begin, page_end) from what relative_attention_stage staged, then calls
// finish(running, sums, reference). Use both planes of the bias table.
template <ushort M, ushort Pages, uint Window, class Lanes, bool Tree, class Scratch, class Finish>
RELATIVE_INLINE inline void relative_attention_pages(
    device bfloat *table,device bfloat *ring,device bfloat *tail,uint kv_head,
    RelativeAttentionPart part, uint page_begin, uint page_end, RelativeAttentionSplits splits,
    threadgroup Scratch &scratch, ushort lane, ushort sg, Finish finish) {
  constexpr ushort N = SplashKvPageTokens, D = SplashRelativeHeadDim, S = SPLASH_RELATIVE_ATTENTION_STATES;
  constexpr ushort Bands = SplashRelativeSimdgroups / Pages, Scored = M / Bands;
  // MPP requires one matrix axis to be a multiple of 16. Compute
  // the same 48-column product in both phases, staging only the bias
  // columns visible to this block of queries.
  constexpr ushort Span = 48, Stored = Scratch::Span, Slack = Stored - N - 1;
  static_assert(M <= Scratch::Rows && M * Pages <= Scratch::PageRows, "attention tile exceeds scratch");
  constexpr ushort Run = Lanes::Run, Stride = Lanes::Stride, Runs = N / Stride, SpanRuns = Span / Stride;
  // Those of the running output, y + 8 q, and the ones among them that the lane scores.
  constexpr ushort HeldRows = M / 8, OwnRows = Scored / 8;
  static_assert(Scored * Bands == M && OwnRows * 8 == Scored, "the simdgroups share a step's rows out evenly");
  static_assert(Bands * Pages == SplashRelativeSimdgroups, "the simdgroups share a step's pages out evenly");
  using CacheElement=bfloat;
  using Score=float;
  using Few = vec<float, Run>;
  using FewHalf = vec<half, Run>;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, band = sg % Bands, slot = sg / Bands;
  const auto scored_row = [&](ushort r) RELATIVE_INLINE { return ushort(y + 8 * (band * OwnRows + r)); };
  const uint least = part.least();
  RelativeAttentionRowPlace place[OwnRows];

#pragma unroll
  for (ushort r=0;r<OwnRows;++r) {
    uint position=part.token(scored_row(r));
    if constexpr (Tree) {
      const uint row=min(uint(scored_row(r)),part.active-1)/3;
      place[r].mask=part.ancestors[row];
      position=part.position+popcount(place[r].mask)-1;
    }
    place[r].position=position;
    place[r].first=Window && position>Window?position-Window:0;
  }
  constexpr auto qk_descriptor =
      matmul2d_descriptor(Scored, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto bias_descriptor =
      matmul2d_descriptor(Scored, Span, S, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto low_descriptor =
      matmul2d_descriptor(Scored, Span, S, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<bias_descriptor, execution_simdgroup> bias;
  matmul2d<low_descriptor, execution_simdgroup> bias_low;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  auto query_rows = tensor(scratch.queries + band * Scored * D, extents<int, D, Scored>(), array<int, 2>{1, D});
  auto state_rows = tensor(scratch.states + band * Scored * S, extents<int, S, Scored>(), array<int, 2>{1, S});
  const auto key_tokens = [](device CacheElement *keys) RELATIVE_INLINE {
    return tensor(keys, extents<int, D, N>(), array<int, 2>{1, 2048});
  };
  const auto table_rows = [](device bfloat *from) RELATIVE_INLINE {
    return tensor(from, extents<int, S, 48>(), array<int, 2>{1, S});
  };
  const auto page_weights = [](threadgroup half *weights) RELATIVE_INLINE {
    return tensor(weights, extents<int, N, M>(), array<int, 2>{1, Scratch::Span});
  };
  const auto value_columns = [](device CacheElement *values) RELATIVE_INLINE {
    return tensor(values, extents<int, 32, N>(), array<int, 2>{1, 2048});
  };
  auto running = pv.template get_destination_cooperative_tensor<decltype(page_weights(nullptr)),
                                                                decltype(value_columns(nullptr)), float>();
#pragma unroll
  for (ushort e = 0; e < Lanes::elements(HeldRows, Runs); ++e) running[e] = 0.0f;
  float sums[OwnRows];
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) sums[r] = 0.0f;
  float reference[HeldRows];
  for (ushort q=0;q<HeldRows;++q)reference[q]=-INFINITY;
  // The rows whose weights passed the limit in the step before; every row before the first step.
  uint raised = ~0u;
  bool opening = true;
  // Orders the staged rows, and a decode step's K/V stored by threads of this threadgroup, before the loads below.
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  // Returns false, adding nothing, if a weight passed the limit; the step then runs again with `raise`.
  // A plain step takes whole pages seen by every row; one without biases lies past every row's extent.
  const auto step = [&](uint first, bool raise, auto general, auto biased) RELATIVE_INLINE {
    constexpr bool General = decltype(general)::value, Biased = decltype(biased)::value;
    // Pages past the run's end read its last page as tokens no row sees: branches around them spill registers.
    const uint page = first + slot;
    const bool held = !General || page < page_end;
    const uint token_start = held ? page * N : SplashRelativeUnseen;
    device bfloat *key_base=part.address(ring,tail,held?page:page_end-1)+kv_head*D;
    // The distance of the page's first column of biases; in a tree, at least that of the longest path.
    const int top = max(int(least) - int(token_start), 0) + Slack;
    threadgroup half *own = scratch.weights + (slot * M + band * Scored) * Stored;
    auto scores = qk.template get_destination_cooperative_tensor<decltype(query_rows), decltype(key_tokens(nullptr)),
                                                                 Score>();
    // FP16 costs a weight at most a factor of e^(1/128) for biases up to 32.
    half kept[Lanes::elements(OwnRows, SpanRuns)];
    if constexpr (Biased) {
      const int from = max(int(SPLASH_RELATIVE_ATTENTION_TABLE_TOP) - top, 0);
      auto window = table_rows(table + from * S);
      auto mixed = bias.template get_destination_cooperative_tensor<decltype(state_rows), decltype(window), float>();
      bias.run(state_rows, window, mixed);
      {
        auto low_window = table_rows(table + (SPLASH_RELATIVE_ATTENTION_TABLE_ROWS + from) * S);
        bias_low.run(state_rows, low_window, mixed);
      }
#pragma unroll
      for (ushort e = 0; e < Lanes::elements(OwnRows, SpanRuns); ++e) kept[e] = half(mixed[e]);
    }
    auto keys = key_tokens(key_base);
    qk.run(query_rows, keys, scores);
    // Not redundant: without it macOS 26.5's driver miscomputes a step whose products read threadgroup memory and
    // whose lanes then write other threadgroup memory. A General part's first step follows the staging's barrier.
    if (!General || !opening) threadgroup_barrier(mem_flags::mem_threadgroup);
    // Run j of the lane's scores of its row r, biased, in powers of two.
    Few score[OwnRows * Runs];
    if constexpr (Biased) {
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r)
#pragma unroll
        for (ushort j = 0; j < Stored / Stride; ++j) {
          FewHalf few;
#pragma unroll
          for (ushort i = 0; i < Run; ++i) few[i] = kept[Lanes::element(r, j, SpanRuns) + i];
          *reinterpret_cast<threadgroup FewHalf *>(own + (y + 8 * r) * Stored + x + Stride * j) = few;
        }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      Few keys = 1.0f;
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        Few raw, added = 0.0f;
#pragma unroll
        for (ushort i = 0; i < Run; ++i) raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
        if constexpr (Biased) {
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            const uint token = token_start + x + Stride * j + i;
            int distance = int(place[r].position) - int(token);
            if constexpr (Tree) {
              // A speculative key's distance follows its ancestors, not
              // its physical slot among siblings.
              if(token>=part.position) {
                const uint before=(1u<<min(8u,token-part.position))-1;
                distance=int(place[r].position-part.position)-int(popcount(place[r].mask&before));
              }
            }
            // A plain step's columns lie in [0, Stored) unclamped: its page ends before the part's least position,
            // and its rows lie within the slack.
            const int column = General ? clamp(top - distance, 0, int(Stored) - 1) : top - distance;
            added[i] = float(own[(y + 8 * r) * Stored + column]);
          }
          added *= SplashLog2E;
        }
        score[r * Runs + j] = fma(raw, keys * scratch.scales[scored_row(r)], added);
      }
    }
    // The weights replace the biases in the same memory, so every lane must have read its biases.
    if constexpr (Biased) simdgroup_barrier(mem_flags::mem_threadgroup);
    // The tokens of run j row r sees.
    const auto seen = [&](ushort r, ushort j) RELATIVE_INLINE {
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint token = token_start + x + Stride * j + i;
        result[i] = token - place[r].first <= place[r].position - place[r].first;
        if constexpr (Tree) {
          if(token>=part.position)result[i]=(place[r].mask >> min(8u,token-part.position)) & 1u;
        }
      }
      return result;
    };
    const auto value_scales = [&](ushort) RELATIVE_INLINE {return Few(1.0f);};
    if constexpr (General) {
      if (raise) {
        // From the raised row's largest weight of the step.
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          float largest = -INFINITY;
#pragma unroll
          for (ushort j = 0; j < Runs; ++j) {
            const Few own_scale = log2(max(value_scales(j), Few(SplashChunkLeastValueScale)));
            const Few of = select(Few(-INFINITY), score[r * Runs + j] + own_scale, seen(r, j));
#pragma unroll
            for (ushort i = 0; i < Run; ++i) largest = max(largest, of[i]);
          }
          largest = matmul_row_max(largest);
          if (x == 0) scratch.reduced[slot * M + scored_row(r)] = largest - SplashChunkHead;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (ushort q = 0; q < HeldRows; ++q) {
          const ushort row = y + 8 * q;
          const float before = reference[q];
          if ((raised >> row) & 1u)
#pragma unroll
            for (ushort p = 0; p < Pages; ++p) reference[q] = max(reference[q], scratch.reduced[p * M + row]);
          const float rescale = reference[q] == before ? 1.0f
                                : before == -INFINITY  ? 0.0f
                                                       : fast::exp2(before - reference[q]);
          if (q / OwnRows == band) sums[q % OwnRows] *= rescale;
#pragma unroll
          for (ushort j = 0; j < Runs; ++j)
#pragma unroll
            for (ushort i = 0; i < Run; ++i) running[Lanes::element(q, j, Runs) + i] *= rescale;
        }
        if (sg == 0 && lane == 0) atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed);
      }
    }
    // The largest value scale counts only tokens the row sees, so that no token past its end moves its bits.
    float added[OwnRows], largest_scale[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[r] = 1.0f;
    }
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const Few values = value_scales(j);
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        Few weight = fast::exp2(score[r * Runs + j] - reference[band * OwnRows + r]);
        FewHalf weighted = FewHalf(weight * values);
        vec<bool, Run> visible = true;
        if constexpr (General) {
          visible = seen(r, j);
          weight = select(Few(0.0f), weight, visible);
          // Clear unseen weights by their bits: their scales may hold a NaN, and fast math may take 0 x NaN for 0.
          weighted = as_type<FewHalf>(select(vec<ushort, Run>(0), as_type<vec<ushort, Run>>(weighted), visible));
        }
#pragma unroll
        for (ushort i = 0; i < Run; ++i) {
          if constexpr (Tree) {
            const uint token=token_start + x + Stride * j + i;
            if (token>=part.position) {
              if (visible[i]) {
                const uint before=(1u<<min(8u,token-part.position))-1;
                const uint depth=popcount(place[r].mask & before);
                scratch.candidate[scored_row(r)*8+depth]=weight[i];
              }
              continue;
            }
          }
          added[r] += weight[i];
        }
        *reinterpret_cast<threadgroup FewHalf *>(own + (y + 8 * r) * Stored + Stride * j + x) = weighted;
      }
    }
    if constexpr (Tree) {
      if (part.position/N == page) {
        // Accumulate the denominator in logical order on the same lanes
        // as single-token decode. Masked keys contribute zero to P x V.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort r=0;r<OwnRows;r++) {
          for(uint d=0;d<=place[r].position-part.position;d++)
            if(((part.position+d)&6u)==x)added[r]+=scratch.candidate[scored_row(r)*8+d];
        }
      }
    }
    if (!raise)
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r)
        if (added[r] * largest_scale[r] >= SplashChunkMostWeight)
          atomic_fetch_or_explicit(&scratch.raised, 1u << scored_row(r), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise) {
      raised = atomic_load_explicit(&scratch.raised, memory_order_relaxed);
      if (raised) return false;
    }
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) sums[r] += added[r];
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      if (General && first + p >= page_end) break;
      auto weights = page_weights(scratch.weights + p * M * Stored);
      auto values = value_columns(part.address(ring,tail,first+p)+1024+kv_head*D+sg*32);
      pv.run(weights, values, running);
    }
    // A barrier must follow the products before the lanes go on, into the finish too.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };

  const uint biased_from=least>1023?(least-1023)/32:0;
  const uint plain_begin=Window && part.end()>Window ? (part.end()-1-Window+31)/32 : 0;
  const uint plain_end=least/32;
  bool raise=true;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    bool stepped;
    if (!plain) stepped = step(first, raise, true_type(), true_type());
    else if (Window != 0 || first + Pages > biased_from) stepped = step(first, false, false_type(), true_type());
    else stepped = step(first, false, false_type(), false_type());
    raise = !stepped;
    if (stepped) first += Pages*splits.count;
    opening = false;
  }
  finish(running, sums, reference);
}


struct RelativeAttentionOutput {
  device const float *gate;
  device const float *sink;
  device bfloat *hidden;
};
// The last split to arrive combines all of them with the sink, one more key with no value. A row whose sums are not
// finite writes zeros. A part that pauses only saves its state.
template <ushort M, ushort Pages, class Lanes, class Running, class Scratch>
RELATIVE_INLINE inline void relative_attention_finish(thread Running &running, thread const float *sums,
                                                      thread const float *references, RelativeAttentionPart part,
                                                      uint kv_head, RelativeAttentionSplits splits,
                                                      RelativeAttentionOutput output, threadgroup Scratch &scratch,
                                                      ushort lane, ushort sg) {
  constexpr ushort D = SplashRelativeHeadDim, HeldRows = M / 8;
  constexpr ushort Bands = SplashRelativeSimdgroups / Pages, OwnRows = HeldRows / Bands;
  constexpr ushort Run = Lanes::Run, Stride = Lanes::Stride, Runs = 32 / Stride;
  constexpr uint Width = SplashRelativeQueryHeads * D;
  using Few = vec<float, Run>;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, thread_index = sg * 32 + lane;
  const bool split = splits.count > 1, keeps = split;
  const uint kept_rows = part.active;
  // Run j of the lane's row r of the running output, and where its split keeps it.
  const auto held = [&](ushort r, ushort j) RELATIVE_INLINE {
    Few few;
#pragma unroll
    for (ushort i = 0; i < Run; ++i) few[i] = running[Lanes::element(r, j, Runs) + i];
    return few;
  };
  const auto kept = [&](uint of, ushort r, ushort j) RELATIVE_INLINE {
    return reinterpret_cast<device coherent(device) Few *>(
        splits.partials + (ulong(of) * Scratch::Rows + y + 8 * r) * D + sg * 32 + x + Stride * j);
  };
  const auto statistic = [&](uint of, uint row) RELATIVE_INLINE {
    return splits.statistics + (ulong(of) * Scratch::Rows + row) * 2;
  };
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    const float sum = matmul_row_sum(sums[r]);
    if (x == 0) scratch.reduced[sg / Bands * M + y + 8 * (sg % Bands * OwnRows + r)] = sum;
  }
#pragma unroll
  for (ushort q = 0; q < HeldRows; ++q) {
    if (sg == 0 && x == 0) scratch.references[y + 8 * q] = references[q];
    if (keeps && y + 8u * q < kept_rows)
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) *kept(splits.split, q, j) = held(q, j);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < kept_rows) {
    float sum = 0.0f;
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) sum += scratch.reduced[p * M + thread_index];
    scratch.totals[thread_index] = sum;
    if (keeps) {
      device coherent(device) float *own = statistic(splits.split, thread_index);
      own[0] = scratch.references[thread_index];
      own[1] = sum;
    }
  }
  if (split && !split_arrive_last(splits.counter, splits.count, thread_index, &scratch.arrival)) return;
  // All splits' statistics at once, not one thread per row waiting for each split. The weights, queries and scales are
  // free by now and hold them.
  threadgroup float *weights = reinterpret_cast<threadgroup float *>(scratch.weights),
                    *split_sums = reinterpret_cast<threadgroup float *>(scratch.queries),
                    *denominators = scratch.scales;
  static_assert(sizeof(scratch.weights) >= M * SPLASH_RELATIVE_ATTENTION_SPLITS * sizeof(float) &&
                    sizeof(scratch.queries) >= M * SPLASH_RELATIVE_ATTENTION_SPLITS * sizeof(float),
                "the rows' splits lie in memory the steps are done with");
  if (split) {
    for (uint i = thread_index; i < part.active * splits.count; i += SplashRelativeSimdgroups * 32) {
      const float2 of = *reinterpret_cast<device const coherent(device) float2 *>(
          statistic(i % splits.count, i / splits.count));
      weights[i] = of.x;
      split_sums[i] = of.y;
    }
  } else if (thread_index < part.active) {
    weights[thread_index] = scratch.references[thread_index];
    split_sums[thread_index] = scratch.totals[thread_index];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < part.active) {
    const uint fused = part.first + thread_index, row = fused / SplashRelativeGroup;
    const uint head = kv_head * SplashRelativeGroup + fused % SplashRelativeGroup;
    const float sink =
        output.sink[row*24+head] * SplashLog2E;
    threadgroup float *own = weights + thread_index * splits.count;
    float reference = sink;
    for (uint of = 0; of < splits.count; ++of) reference = max(reference, own[of]);
    float denominator = 0.0f;
    for (uint of = 0; of < splits.count; ++of) {
      own[of] = fast::exp2(own[of] - reference);
      denominator += own[of] * split_sums[thread_index * splits.count + of];
    }
    denominators[thread_index] = denominator + fast::exp2(sink - reference);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Few numerators[HeldRows * Runs];
#pragma unroll
  for (ushort q = 0; q < HeldRows * Runs; ++q) numerators[q] = 0.0f;
  for (uint of = 0; of < splits.count; ++of)
#pragma unroll
    for (ushort r = 0; r < HeldRows; ++r) {
      const uint row = y + 8u * r;
      const bool live = row < part.active;
      const float weight = live ? weights[row * splits.count + of] : 0.0f;
#pragma unroll
      for (ushort j = 0; j < Runs; ++j)
        numerators[r * Runs + j] +=
            weight * (of == splits.split ? held(r, j) : live ? Few(*kept(of, r, j)) : Few(0.0f));
    }
#pragma unroll
  for (ushort r = 0; r < HeldRows; ++r) {
    const uint row = y + 8u * r;
    if (row >= part.active) continue;
    const uint fused = part.first + row;
    const ulong packed = fused / SplashRelativeGroup;
    const uint head = kv_head * SplashRelativeGroup + fused % SplashRelativeGroup;
    const float denominator = denominators[row];
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const uint column = head * D + sg * 32 + x + Stride * j;
      const Few gates=*reinterpret_cast<device const Few *>(output.gate+packed*Width+column);
      const Few quotient = denominator > 0.0f ? numerators[r * Runs + j] / denominator : Few(0.0f);
      vec<bfloat, Run> value;
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        value[i] = bfloat(float(bfloat(quotient[i])) * splash_sigmoid(float(gates[i])));
      *reinterpret_cast<device vec<bfloat, Run> *>(output.hidden + packed * Width + column) = value;
    }
  }

  if(split)split_release(splits.counter,thread_index);
}

// The relative-bias table is in decreasing distance order. Pad the
// two ends so a matmul can load a whole 48-wide band of distances.
kernel void ink_bias_table(device const float *bias [[buffer(0)]],device bfloat *out [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  const uint distance=SPLASH_RELATIVE_ATTENTION_TABLE_TOP-i/16;
  const float v=distance<1024?bias[distance*16+i%16]:0.f;
  const bfloat hi=bfloat(v);
  out[i]=hi;
  out[SPLASH_RELATIVE_ATTENTION_TABLE_ROWS*16+i]=bfloat(v-float(hi));
}

// One row per 16 SIMD groups. Reorder the tentative rows on this branch
// into their logical positions before reducing. The committed prefix is
// read directly except for its final partial page.
kernel void ink_branch_pages(device const bfloat4 *ring [[buffer(0)]],device bfloat4 *tail [[buffer(1)]],
                            constant uint *paths [[buffer(14)]],constant uint *p [[buffer(15)]],
                            uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  uint branch=group.y+1, row=group.x/16, col=(group.x%16)*32+lane;
  uint t=(p[0]/32)*32+row;
  constant uint *section=p+4+branch*3;
  uint last=section[0]+section[1]-1;
  uint depth=t-p[0];
  uint at=t<p[0]?t:p[0]+((paths[last+1]>>(min(depth,7u)*3))&7);
  bfloat4 value=t<p[0] || depth<=(paths[last+1]>>24)?ring[(at%p[1])*512+col]:bfloat4(bfloat(0.f));
  tail[(branch*64+row)*512+col]=value;
}

template <ushort M, ushort Pages, uint Window, bool Tree=false, class Scratch>
inline void ink_attend_part(device const float4 *q,device const float4 *rel,device bfloat *ring,device bfloat *tail,
                            device bfloat *bias,RelativeAttentionOutput out,RelativeAttentionPart part,
                            uint head,uint page_begin,uint page_end,RelativeAttentionSplits splits,
                            threadgroup Scratch &scratch,ushort lane,ushort sg) {
  constexpr float scale=0.08838834764831845f*SplashLog2E;
  for(ushort u=sg;u<M;u+=4){
    uint fused=part.first+min(uint(u),part.active-1);
    uint index=fused/3*24+head*3+fused%3;
    reinterpret_cast<threadgroup bfloat4 *>(scratch.queries+u*128)[lane]=bfloat4(q[index*32+lane]);
    if(lane<4)reinterpret_cast<threadgroup bfloat4 *>(scratch.states+u*16)[lane]=bfloat4(rel[index*4+lane]);
    if(!lane)scratch.scales[u]=u<part.active?scale:0.f;
  }
  relative_attention_pages<M,Pages,Window,MatmulLanePairs,Tree>(bias,ring,tail,head,part,page_begin,page_end,splits,
    scratch,lane,sg,[&](thread auto &running,thread const float *sums,thread const float *references) RELATIVE_INLINE {
      relative_attention_finish<M,Pages,MatmulLanePairs>(running,sums,references,part,head,splits,out,scratch,lane,sg);
    });
}

template<uint Window,bool Tree,bool Prompt>
inline void ink_relative(device const float4 *q,device const float4 *rel,device bfloat *ring,device bfloat *tail,
                         device bfloat *bias,RelativeAttentionOutput out,device coherent(device) float *partials,
                         device coherent(device) float *statistics,device atomic_uint *counters,constant uint *p,
                         uint2 group,ushort lane,ushort sg,threadgroup RelativeAttentionScratch<Prompt,Tree> &scratch) {
  const uint origin=p[0], n=p[2];
  const uint head=group.x%8, split=group.x/8, tile=group.y;
  constexpr bool decode = !Prompt;
  uint first,active,least,anchor;
  if constexpr (decode) {
    constant uint *section=p+4+3*tile;
    first=3*section[0];
    active=3*section[1];
    least=anchor=origin+section[2];
  }else{
    // Each token contributes three queries per KV head. Keep the same
    // 32-query boundaries even when a checkpoint splits the prompt.
    const uint base=(origin*3/32+tile)*32;
    first=max(base,origin*3)-origin*3;
    active=min(3*(origin+n),base+32)-(origin*3+first);
    least=origin+first/3;
    anchor=base/3;
  }
  RelativeAttentionPart part{least,first,active,p[1]/32,
       decode && tile>0?origin/32:~0u,tile*64*2048,p+7};
  const uint end=part.end();
  if constexpr (Prompt) {
    const uint begin=Window && anchor>=1023?(anchor-1023)/32:0;
    RelativeAttentionSplits whole{partials,statistics,counters,0,1};
    ink_attend_part<32,2,Window>(q,rel,ring,tail,bias,out,part,head,begin,(end+31)/32,
                                 whole,scratch,lane,sg);
  } else {
    const uint begin = Window && least >= 1023 ? (least - 1023) / 128 : 0;
    const uint count = min(32u, (end + 127) / 128 - begin);
    if (split >= count) return;
    // Keep the same partition for an absolute page when the tree changes.
    const uint slot = (tile * 8 + head) * 32;
    RelativeAttentionSplits splits{partials + slot * 32 * 128, statistics + slot * 32 * 2,
                                    counters + tile * 8 + head, split, count};
    const auto run = [&](auto size) {
      ink_attend_part<decltype(size)::value,4,Window,Tree>(q,rel,ring,tail,bias,out,part,head,4*(begin+split),
                                                          (end+31)/32,splits,scratch,lane,sg);
    };
    if constexpr (Tree) {
      run(integral_constant<ushort,24>{});
    } else {
      if (part.active <= 8) run(integral_constant<ushort,8>{});
      else if (part.active <= 16) run(integral_constant<ushort,16>{});
      else run(integral_constant<ushort,24>{});
    }
  }
}

// Metal shader validation also reserves shadow memory for this threadgroup.
#define INK_RELATIVE(W,K,T,P) \
kernel void K(device const float4 *q [[buffer(0)]],device const float4 *rel [[buffer(1)]], \
              device bfloat *ring [[buffer(2)]],device bfloat *tail [[buffer(3)]],device bfloat *bias [[buffer(4)]], \
              device const float *gate [[buffer(5)]],device const float *sink [[buffer(6)]],device bfloat *hidden [[buffer(7)]], \
              device coherent(device) float *partials [[buffer(8)]],device coherent(device) float *statistics [[buffer(9)]], \
              device atomic_uint *counters [[buffer(10)]],constant uint *p [[buffer(15)]],uint2 group [[threadgroup_position_in_grid]], \
              ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { \
  threadgroup RelativeAttentionScratch<P,T> scratch; \
  static_assert(sizeof(scratch) <= 16384, "reserve room for shader validation"); \
  ink_relative<W,T,P>(q,rel,ring,tail,bias,{gate,sink,hidden},partials,statistics,counters,p,group,lane,sg,scratch); \
}
INK_RELATIVE(1023,ink_relative_prompt_window,false,true)
INK_RELATIVE(0,ink_relative_prompt_full,false,true)
INK_RELATIVE(1023,ink_relative_window,false,false)
INK_RELATIVE(0,ink_relative_full,false,false)
INK_RELATIVE(1023,ink_relative_tree_window,true,false)
INK_RELATIVE(0,ink_relative_tree_full,true,false)
#undef INK_RELATIVE
