// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/{moe,moe_gguf}.metal,
// common/moe_gguf_expert_tile.h and abi/MoE.h. See README.md and THIRD_PARTY_NOTICES.
// BQEngine: one Qwen4 lane, separate GGUF planes for gate/up/down,
// 256 resident experts and a single additional shared Q8_0 expert.

struct QwenTile {
  uint expert, rows, first;
};

// Assign every route a row. The inverse map lets the combine reduce the
// original eight routes in rank order even though the gather is parallel.
// The shared expert gets a contiguous suffix in input order.
kernel void qwen_groups(device const uint *ids [[buffer(0)]], device QwenTile *tiles [[buffer(1)]],
                        device uint *grid [[buffer(2)]], device uint *routes [[buffer(3)]],
                        device uint *reverse [[buffer(4)]], constant uint *p [[buffer(15)]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[256], cursors[256];
  threadgroup uint first[256];
  threadgroup uint2 totals[8];
  const uint n = p[0], cap = p[1], size = n * 8;
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < size; i += 256)
    atomic_fetch_add_explicit(&counts[ids[i]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rows = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint2 own = uint2((rows + cap - 1) / cap, rows);
  uint2 prefix = simd_prefix_exclusive_sum(own);
  if (lane == 31)
    totals[sg] = prefix + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint used = 0;
  for (uint i = 0; i < 8; ++i) {
    if (i < sg)
      prefix += totals[i];
    used += totals[i].x;
  }
  first[tid] = prefix.y;
  for (uint i = 0; i < own.x; ++i)
    tiles[prefix.x + i] = {tid, min(cap, rows - cap * i), prefix.y + cap * i};
  const uint shared = (n + cap - 1) / cap, live = used + shared;
  if (tid < shared)
    tiles[used + tid] = {256, min(cap, n - tid * cap), size + tid * cap};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < size; i += 256) {
    const uint id = ids[i];
    const uint row = first[id] + atomic_fetch_add_explicit(&cursors[id], 1u, memory_order_relaxed);
    routes[row] = i / 8;
    reverse[i] = row;
  }
  for (uint i = tid; i < n; i += 256)
    routes[size + i] = i;
  if (tid == 0) {
    device uint4 *grids = reinterpret_cast<device uint4 *>(grid);
    grids[0] = uint4(16, live, 1, 0);
    grids[1] = uint4(32, live, 1, 0);
    grids[2] = uint4(live * 48, 1, 1, 0);
  }
  if (cap == 8)
    for (uint j = tid; j < live * 33; j += 256)
      grid[12 + j] = 0;
}

kernel void qwen_gather(device const uint4 *x [[buffer(0)]], device const uint *routes [[buffer(1)]],
                        device uint4 *grouped [[buffer(2)]], constant uint *p [[buffer(15)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint row = pos.y * 8 + tid / 32, c = pos.x * 32 + tid % 32;
  if (row < p[0])
    grouped[row * 256 + c] = x[routes[row] * 256 + c];
}

kernel void qwen_combine(device const bfloat4 *experts [[buffer(0)]], device const uint *reverse [[buffer(1)]],
                         device const float *weights [[buffer(2)]], device const float *gate [[buffer(3)]],
                         device float4 *out [[buffer(4)]], constant uint *p [[buffer(15)]],
                         uint2 pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint row = pos.y, c = pos.x * 128 + tid;
  float4 total = 0;
  for (uint slot = row * 8; slot < row * 8 + 8; ++slot)
    total += weights[slot] * float4(experts[reverse[slot] * 512 + c]);
  total += gate[row] * float4(experts[(p[0] * 8 + row) * 512 + c]);
  out[row * 512 + c] = float4(bfloat4(total));
}

struct QwenSegment {
  device uchar *a, *b, *meta;
};
template <class F, uint K, uint N>
inline QwenSegment qwen_segment(device uchar *w, constant uint *p, uint expert) {
  const uint g = expert * N * (K / 32);
  return {w + g * F::P0, w + p[0] + g * F::P1, w + p[1] + g / F::MetaGroups * F::MetaBytes};
}

// Gate and up share the inputs and the two halves of the threadgroup
// staging buffer. Keep the accumulator out of line as in the upstream tile.
template <class F, ushort R>
__attribute__((noinline)) void qwen_project_gu(device bfloat *x, QwenSegment w, uint origin,
                                               threadgroup half *stage, uint lane) {
  auto acc = staged_accumulator<R, 32, 32>(x, 2048, stage);
  gguf_zero(acc);
  staged_accumulate<F, R, 32, 32>(x, w.a, w.b, w.meta, 2048, origin, stage, nullptr, lane, 0, 64, 0, acc);
  gguf_elements(acc, [&](uint row, uint c, float v) {
    reinterpret_cast<threadgroup bfloat *>(stage)[row * 32 + c] = bfloat(v);
  });
}

template <class F, ushort R, bool Decode, class Output>
inline void qwen_gu(device bfloat *input, device const uint *routes, QwenTile tile, device uchar *w,
                    constant uint *p, uint column, uint lane, uint sg, threadgroup half *stage, Output out,
                    bool grouped) {
  const auto weights = qwen_segment<F, 2048, 512>(w, p, tile.expert % 256);
  device bfloat *x = input + (Decode ? 0 : tile.first * 2048);
  const auto at = [&](uint r) { return Decode ? routes[tile.first + r] : r; };
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  const auto store = [&](uint r, float up, float g) {
    out[(tile.first + r) * 512 + column + lane] = bfloat(up * qwen_silu(g));
  };
  const auto few = [&](auto rows) {
    constexpr ushort M = decltype(rows)::value;
    float sums[M];
    column_dot_rows<F, M>([&](uint r) { return x + at(r) * 2048; }, M, 2048, weights.a, weights.b, weights.meta,
                          column + lane, 0, 64, nullptr, sums, grouped);
    if (!sg)
      for (uint r = 0; r < M; ++r)
        gate[r * 32 + lane] = bfloat(sums[r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg)
      for (uint r = 0; r < M; ++r)
        store(r, float(bfloat(sums[r])), float(gate[r * 32 + lane]));
  };
  if (tile.rows == 1) {
    few(integral_constant<ushort, 1>{});
    return;
  }
  if (tile.rows == 2) {
    few(integral_constant<ushort, 2>{});
    return;
  }
  threadgroup half *my = stage + sg * kStagedSimdgroupStage;
  qwen_project_gu<F, R>(x, weights, column, my, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) {
    threadgroup bfloat *up = reinterpret_cast<threadgroup bfloat *>(my);
    for (uint r = 0; r < tile.rows; ++r) {
      const uint index = at(r) * 32 + lane;
      store(r, float(up[index]), float(gate[index]));
    }
  }
}

template <class F, ushort R, class Input>
inline void qwen_down(Input middle, QwenTile tile, device uchar *w, constant uint *p, uint column, uint lane,
                      threadgroup half *stage, device bfloat *output, bool grouped) {
  const auto weights = qwen_segment<F, 512, 2048>(w, p, tile.expert % 256);
  auto x = middle + tile.first * 512;
  device bfloat *out = output + tile.first * 2048 + column;
  const auto few = [&](auto rows) {
    constexpr ushort M = decltype(rows)::value;
    float sums[M];
    column_dot_rows<F, M>([&](uint r) { return x + r * 512; }, M, 512, weights.a, weights.b, weights.meta,
                          column + lane, 0, 16, nullptr, sums, grouped);
    for (uint r = 0; r < M; ++r)
      out[r * 2048 + lane] = bfloat(sums[r]);
  };
  if (tile.rows == 1) {
    few(integral_constant<ushort, 1>{});
    return;
  }
  if (tile.rows == 2) {
    few(integral_constant<ushort, 2>{});
    return;
  }
  auto acc = staged_accumulator<R, 32, 32>(x, 512, stage);
  gguf_zero(acc);
  if constexpr (kCoherentInput<Input>) {
    staged_accumulate<F, R, 32, 32>(x, weights.a, weights.b, weights.meta, 512, column, stage, nullptr, lane, 0,
                                    16, 0, acc, dextents<int, 1>{int(tile.rows)});
  } else {
    staged_accumulate<F, R, 32, 32>(x, weights.a, weights.b, weights.meta, 512, column, stage, nullptr, lane, 0,
                                    16, 0, acc);
  }
  gguf_elements(acc, [&](uint r, uint c, float v) {
    if (r < tile.rows)
      out[r * 2048 + c] = bfloat(v);
  });
}

template <class F, ushort R, bool Decode, class Output>
inline void qwen_pair(device bfloat *x, QwenTile tile, device const uint *routes, device uchar *gate,
                      device uchar *up, device uchar *sgate, device uchar *sup, constant uint *p, uint col,
                      uint lane, uint sg, threadgroup half *stage, Output out, bool grouped = false) {
  if (tile.expert == 256)
    qwen_gu<FmtQ80, R, Decode>(x, routes, tile, sg ? sup : sgate, p + 4, col * 32, lane, sg, stage, out,
                               grouped);
  else
    qwen_gu<F, R, Decode>(x, routes, tile, sg ? up : gate, p, col * 32, lane, sg, stage, out, grouped);
}
template <class F, ushort R, class Input>
inline void qwen_project_down(Input x, QwenTile tile, device uchar *w, device uchar *shared, constant uint *p,
                              uint col, uint lane, uint sg, threadgroup half *stage, device bfloat *out,
                              bool grouped = false) {
  const uint first = col * 64 + sg * 32;
  threadgroup half *my = stage + sg * kStagedSimdgroupStage;
  if (tile.expert == 256)
    qwen_down<FmtQ80, R>(x, tile, shared, p + 6, first, lane, my, out, grouped);
  else
    qwen_down<F, R>(x, tile, w, p + 2, first, lane, my, out, grouped);
}

// A final one- or two-row fragment of a larger expert still belongs to
// the matrix route. The entire expert must fit for column accumulation.
inline bool qwen_column_tile(device const QwenTile *tiles, uint t, bool grouped) {
  return grouped && tiles[t].rows <= 2 && (t == 0 || tiles[t - 1].expert != tiles[t].expert);
}

#define QW_LIVE(tiles, pos)                                                                                    \
  if (tiles[pos.y].rows <= 8)                                                                                  \
    run(integral_constant<ushort, 8>{});                                                                       \
  else if (tiles[pos.y].rows <= 16)                                                                            \
    run(integral_constant<ushort, 16>{});                                                                      \
  else                                                                                                         \
    run(integral_constant<ushort, 32>{});
#define QW_GU(F, NAME)                                                                                         \
  kernel void NAME(device bfloat *x [[buffer(0)]], device const QwenTile *tiles [[buffer(1)]],                 \
                   device const uint *routes [[buffer(2)]], device uchar *g [[buffer(3)]],                     \
                   device uchar *u [[buffer(4)]], device uchar *sgate [[buffer(5)]],                           \
                   device uchar *sup [[buffer(6)]], device bfloat *y [[buffer(7)]],                            \
                   constant uint *p [[buffer(15)]], uint2 pos [[threadgroup_position_in_grid]],                \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {      \
    threadgroup half stage[kStagedStages];                                                                     \
    const auto run = [&](auto r) {                                                                             \
      qwen_pair<F, decltype(r)::value, false>(x, tiles[pos.y], routes, g, u, sgate, sup, p, pos.x, lane, sg,   \
                                              stage, y, qwen_column_tile(tiles, pos.y, p[8]));                 \
    };                                                                                                         \
    QW_LIVE(tiles, pos)                                                                                        \
  }
#define QW_DOWN(F, NAME)                                                                                       \
  kernel void NAME(device bfloat *x [[buffer(0)]], device const QwenTile *tiles [[buffer(1)]],                 \
                   device uchar *w [[buffer(2)]], device uchar *shared [[buffer(3)]],                          \
                   device bfloat *y [[buffer(4)]], constant uint *p [[buffer(15)]],                            \
                   uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],        \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                               \
    threadgroup half stage[kStagedStages];                                                                     \
    const auto run = [&](auto r) {                                                                             \
      qwen_project_down<F, decltype(r)::value>(x, tiles[pos.y], w, shared, p, pos.x, lane, sg, stage, y,       \
                                               qwen_column_tile(tiles, pos.y, p[8]));                          \
    };                                                                                                         \
    QW_LIVE(tiles, pos)                                                                                        \
  }
QW_GU(FmtQ4K, qwen_gu_q4k)
QW_GU(FmtQ5K, qwen_gu_q5k)
QW_DOWN(FmtQ5K, qwen_down_q5k)
QW_DOWN(FmtQ6K, qwen_down_q6k)
#undef QW_GU
#undef QW_DOWN
#undef QW_LIVE

// One dispatch for both halves. Each active tile has 16 gate/up and
// 32 down groups. A down group that stops polling hands responsibility
// to the last arriving gate/up group for that tile.
template <class Gate, class Down>
inline void qwen_chain(device bfloat *x, device const QwenTile *tiles, device const uint *routes,
                       device uint *grid, device uchar *g, device uchar *u, device uchar *d,
                       device uchar *sgate, device uchar *sup, device uchar *sdown,
                       device coherent(device) bfloat *middle, device bfloat *out, constant uint *p, uint i,
                       uint lane, uint sg, threadgroup half *stage, threadgroup uint *arrival,
                       threadgroup uint *marks) {
  const uint tid = sg * 32 + lane, live = grid[1];
  device atomic_uint *counters = reinterpret_cast<device atomic_uint *>(grid + 12);
  const auto project = [&](uint col, uint t) {
    qwen_project_down<Down, 8>(middle, tiles[t], d, sdown, p, col, lane, sg, stage, out);
  };
  if (i < 16 * live) {
    const uint t = i / 16;
    qwen_pair<Gate, 8, true>(x, tiles[t], routes, g, u, sgate, sup, p, i % 16, lane, sg, stage, middle);
    device atomic_uint *tile = counters + t * 33;
    if (!split_arrive_last(tile, 16, tid, arrival))
      return;
    if (tid < 32)
      marks[tid] = atomic_exchange_explicit(tile + 1 + tid, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32; ++j) {
      if (marks[j] == 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        project(j, t);
      }
    }
    return;
  }
  const uint j = i - 16 * live, t = j / 32, col = j % 32;
  device atomic_uint *mark = counters + t * 33 + 1 + col;
  if (!tid) {
    bool ready = false;
    for (uint poll = 0; poll < 4096 && !ready; poll++)
      ready = atomic_load_explicit(mark, memory_order_relaxed) == 1;
    arrival[0] = ready || atomic_exchange_explicit(mark, 2u, memory_order_relaxed) == 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!arrival[0])
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  project(col, t);
}
#define QW_CHAIN(G, D, NAME)                                                                                   \
  kernel void NAME(device bfloat *x [[buffer(0)]], device const QwenTile *tiles [[buffer(1)]],                 \
                   device const uint *routes [[buffer(2)]], device uint *grid [[buffer(3)]],                   \
                   device uchar *g [[buffer(4)]], device uchar *u [[buffer(5)]],                               \
                   device uchar *d [[buffer(6)]], device uchar *sgate [[buffer(7)]],                           \
                   device uchar *sup [[buffer(8)]], device uchar *sdown [[buffer(9)]],                         \
                   device coherent(device) bfloat *middle [[buffer(10)]], device bfloat *out [[buffer(11)]],   \
                   constant uint *p [[buffer(15)]], uint i [[threadgroup_position_in_grid]],                   \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {      \
    threadgroup half stage[kStagedStages];                                                                     \
    threadgroup uint arrival[1], marks[32];                                                                    \
    qwen_chain<G, D>(x, tiles, routes, grid, g, u, d, sgate, sup, sdown, middle, out, p, i, lane, sg, stage,   \
                     arrival, marks);                                                                          \
  }
QW_CHAIN(FmtQ4K, FmtQ5K, qwen_chain_q45)
QW_CHAIN(FmtQ4K, FmtQ6K, qwen_chain_q46)
QW_CHAIN(FmtQ5K, FmtQ6K, qwen_chain_q56)
#undef QW_CHAIN
