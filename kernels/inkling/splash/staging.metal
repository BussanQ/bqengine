// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/common/{activation,softcapped_swiglu,sgmatrix,split_reduce,gguf_staged,gguf_column_tile,gguf_staged_tile}.h.
// BQEngine changes: retain column and staged tiles for directly bound planes. See README.md and THIRD_PARTY_NOTICES.

// Every kernel takes e^-x as fast::exp2(-x * log2(e)).
template <class T> inline T splash_silu(T x) {
  return x / (1.0f + fast::exp2(-1.44269504089f * x));
}
template <class T> inline T splash_sigmoid(T x) {
  return 1.0f / (1.0f + fast::exp2(-1.44269504089f * x));
}

using namespace metal;

struct MoeSiluGate {
  static float value(float up, float gate) { return up * splash_silu(gate); }
};
// The sigmoid sees the raw gate; only the linear factors are softcapped.
template <uint GateCap, uint UpCap> struct SoftcappedSwiglu {
  static float value(float up, float gate) {
    const float gate_cap = float(GateCap), up_cap = float(UpCap);
    return gate_cap * precise::tanh(gate / gate_cap) * splash_sigmoid(gate) *
           (up_cap * precise::tanh(up / up_cap));
  }
};

using namespace metal;

namespace sgmatrix {
// A lane's thread_elements() are M[fm][fn] and M[fm][fn + 1].
struct Lane {
  ushort fm;
  ushort fn;
};
inline Lane lane_map(uint lane) {
  const uint qid = lane >> 2;
  Lane l;
  l.fm = ushort((qid & 4) | ((lane >> 1) & 3));
  l.fn = ushort(((qid & 2) << 1) | ((lane & 1) << 1));
  return l;
}

template <typename T>
__attribute__((always_inline)) inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
  return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

// c += a x b. A simdgroup_matrix that outlives this call would be kept in thread memory, not registers.
template <typename T, typename U = T>
__attribute__((always_inline)) inline void
mma_acc(thread float2 &c, vec<T, 2> a, vec<U, 2> b) {
  simdgroup_matrix<T, 8, 8> A;
  simdgroup_matrix<U, 8, 8> B;
  simdgroup_matrix<float, 8, 8> C, D;
  te(A) = a;
  te(B) = b;
  te(C) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = te(D);
}
} // namespace sgmatrix

using namespace metal;

// The last threadgroup of an output tile to arrive adds the partials, which each stored through a device
// coherent(device) pointer, in split order, and resets the counter.

// True in every thread of the threadgroup that arrives last. Another threadgroup's store is visible only between two
// device-scope fences, the storing thread's after it and the loading thread's before it, so every thread fences.
inline bool split_arrive_last(device atomic_uint *counter, uint splits,
                              uint thread_index, threadgroup uint *arrival) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_none);
  if (thread_index == 0)
    *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (*arrival != splits - 1)
    return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  return true;
}

// split_arrive_last where one simdgroup alone stores the partials and arrives.
inline bool split_arrive_last_simdgroup(device atomic_uint *counter, uint splits, uint lane) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  simdgroup_barrier(mem_flags::mem_none);
  uint arrival = 0;
  if (lane == 0)
    arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  if (simd_broadcast(arrival, 0) != splits - 1)
    return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  return true;
}

// The first `count` sums of load(split, i) over the splits, a power of two: the loads of two splits are in flight together.
template <ushort N, class T, class Load>
__attribute__((always_inline)) inline void split_sums(thread T (&sums)[N], uint splits, uint count, Load load) {
#pragma clang fp reassociate(off)
#pragma unroll
  for (ushort i = 0; i < N; ++i) sums[i] = T(0.0f);
  for (uint s = 0; s < splits; s += 2) {
    T even[N], odd[N];
#pragma unroll
    for (ushort i = 0; i < N; ++i)
      if (i < count) even[i] = load(s, i), odd[i] = load(s + 1, i);
#pragma unroll
    for (ushort i = 0; i < N; ++i)
      if (i < count) sums[i] = sums[i] + even[i] + odd[i];
  }
}
// `Threads` share a tile's sums evenly: a thread's own count would part its loads. at() is a partial's address.
template <uint Columns, uint Rows, uint Threads, uint Tensors = 1, class At, class Store>
__attribute__((always_inline)) inline void split_add(uint splits, uint rows, uint thread_index, At at, Store store) {
  constexpr uint Share = (Rows * Columns + Threads - 1) / Threads, Width = Share > 2 ? 4 : Share, Across = Columns / Width,
                 Step = Threads / Across, Most = (Rows + Step - 1) / Step,
                 Sums = 16 / (Width * Tensors), Pass = Most < Sums ? Most : Sums; // 48 registers with the loads
  typedef conditional_t<Width == 1, float, vec<float, Width == 1 ? 2 : Width>> Wide;
  const uint count = (rows - 1) / Step + 1, column = thread_index % Across * Width;
  const auto row = [&](uint i) { return thread_index / Across + i * Step; };
  if (row(0) >= rows) return;
  for (uint first = 0; first < Most; first += Pass) {
    Wide sums[Pass * Tensors];
    split_sums(sums, splits, (max(count, first) - first) * Tensors, [&](uint s, uint i) {
      const uint r = first + i / Tensors;
      return *reinterpret_cast<device coherent(device) const Wide *>(
          at(s, r ? min(row(r), rows - 1) : row(0), column, i % Tensors)); // clamped, row(0) takes uniform registers
    });
#pragma unroll
    for (ushort i = 0; i < Pass; ++i)
      if (row(first + i) < rows)
#pragma unroll
        for (ushort c = 0; c < Width; ++c) {
          // Through a float pointer into `sums`, an M6's shader validation overwrites products the lane still holds.
          const auto sum = [&](ushort t) {
            if constexpr (Width == 1) return sums[i * Tensors + t]; else return sums[i * Tensors + t][c];
          };
          if constexpr (Tensors == 1) store(row(first + i), column + c, sum(0));
          else store(row(first + i), column + c, sum(0), sum(1));
        }
  }
}

inline void split_release(device atomic_uint *counter, uint thread_index) {
  if (thread_index == 0)
    atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

// Decodes one column's group of 32 to half, each value rounded once. Includers must set
// `#pragma clang fp reassociate(off)` first, so that the source order of float operations holds.
template <class F>
inline half2 staged_linear(uint pair, float s, float m) {
  // 0x6400 is half 1024, whose ulp is 1: or-ing a code into its mantissa makes 1024 + code, exactly.
  const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
  if constexpr (F::Zero) return half2(code * s);
  else return half2(fma(code, float2(s), float2(m)));
}
// Direct reads a linear format's codes as they lie: 8-bit ones as bytes, others as the low bits of halves, 2^-24 times
// each, under a scale 2^24 times as large. The code offset is in m.
struct DequantCoef { float2 s, m; };
template <class F, bool Direct = F::Kind == QuantLinear> inline DequantCoef dequant_coef(QuantCoef k) {
  if constexpr (Direct && F::Zero != 0) k.m = -k.s * float(F::Zero);
  if constexpr (Direct && !QuantWideCodes<F>::value) k.s *= 0x1p24f;
  return {k.s, k.m};
}
// The coefficients of chunk q in group j of the meta unit at `m`, for a lane that reads one group in eight.
template <class F> inline DequantCoef dequant_coef_at(device uchar *m, ushort j, typename F::Chunk q) {
  if constexpr (F::OwnScales) return dequant_coef<F>(F::coefAt(m, j));
  else if constexpr (F::ScaleInChunk) return dequant_coef<F>(F::coef(F::loadMeta(m), q));
  else return dequant_coef<F>(F::coef(F::loadMeta(m), j));
}
// Gives a grid's magnitudes, or their products, the signs of chunk q.
template <class F> inline void quant_grid_signs(typename F::Chunk q, thread half4 &lo, thread half4 &hi) {
  lo = select(lo, -lo, bool4(F::negated(q, 0), F::negated(q, 1)));
  hi = select(hi, -hi, bool4(F::negated(q, 2), F::negated(q, 3)));
}
// One chunk c of a group: lo holds elements 4c..4c+3, hi elements 16+4c..16+4c+3.
template <class F, bool Direct = F::Kind == QuantLinear>
inline void dequant_chunk(typename F::Chunk q, DequantCoef k, threadgroup half2 *tl, thread half4 &lo,
                          thread half4 &hi) {
  if constexpr (Direct && QuantWideCodes<F>::value) {
    lo = half4(fma(float4(as_type<uchar4>(q.x)), float4(k.s.x), float4(k.m.x)));
    hi = half4(fma(float4(as_type<uchar4>(q.y)), float4(k.s.y), float4(k.m.y)));
  } else if constexpr (Direct) {
    const uint4 codes = F::codes(q);
    lo = half4(fma(float4(as_type<half4>(codes.xy)), float4(k.s.x), float4(k.m.x)));
    hi = half4(fma(float4(as_type<half4>(codes.zw)), float4(k.s.y), float4(k.m.y)));
  } else if constexpr (F::Kind == QuantLinear) {
    const uint4 p = F::codes(q);
    lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
    hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
  } else if constexpr (F::Kind == QuantCodebook) {   // value * s in Scale, then to half, as the reference rounds it
    typedef typename F::Scale S;
    const uchar4 b = as_type<uchar4>(F::indices(q));
    lo = half4(half2(vec<S, 2>(tl[b.x]) * S(k.s.x)), half2(vec<S, 2>(tl[b.y]) * S(k.s.x)));
    hi = half4(half2(vec<S, 2>(tl[b.z]) * S(k.s.y)), half2(vec<S, 2>(tl[b.w]) * S(k.s.y)));
  } else if constexpr (F::Kind == QuantInt8) {
    typedef typename F::Scale S;
    const uint2 v = F::values(q);
    lo = half4(vec<S, 4>(as_type<char4>(v.x)) * S(k.s.x));
    hi = half4(vec<S, 4>(as_type<char4>(v.y)) * S(k.s.y));
  } else if constexpr (F::Kind == QuantFloat8) {   // exact halves times s in float, then to half, as the reference
    const uint2 v = F::values(q);
    lo = half4(float4(quant_e4m3_word(v.x)) * k.s.x);
    hi = half4(float4(quant_e4m3_word(v.y)) * k.s.y);
  } else if constexpr (F::Kind == QuantFloat16) {   // the values times s in float, then to half
    typedef vec<typename F::Value, 2> V2;
    const uint4 v = F::values(q);
    lo = half4(float4(float2(as_type<V2>(v.x)), float2(as_type<V2>(v.y))) * k.s.x);
    hi = half4(float4(float2(as_type<V2>(v.z)), float2(as_type<V2>(v.w))) * k.s.y);
  } else {
    const uint2 w = F::words(q);
    lo = half4(float4(as_type<half4>(F::halves(w.x))) * k.s.x);
    hi = half4(float4(as_type<half4>(F::halves(w.y))) * k.s.y);
    quant_grid_signs<F>(q, lo, hi);
  }
}
template <class F, bool Direct = F::Kind == QuantLinear, class Sink>
inline void dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl, Sink sink) {
  DequantCoef k;
  if constexpr (F::ScaleInChunk) k = dequant_coef<F, Direct>(F::coef(meta, F::chunk(w, 0)));
  else k = dequant_coef<F, Direct>(F::coef(meta, j));
#pragma unroll
  for (ushort c = 0; c < 4; ++c) {
    half4 lo, hi;
    dequant_chunk<F, Direct>(F::chunk(w, c), k, tl, lo, hi);
    sink(c, lo, hi);
  }
}
// Wide reads Q4_K and 8-bit codes directly: a matmul2d tile below 32 rows then leaves the fp64 bound under validation.
template <class F, bool Wide = false>
inline void dequant32(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl,
                      threadgroup half *dst) {
  constexpr bool Direct = Wide && (F::Id == GGUF_FMT_Q4K || QuantWideCodes<F>::value);
  dequant32_chunks<F, Direct>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
    *((threadgroup half4 *)(dst + 4 * c)) = lo; *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi;
  });
}

// Whether other threadgroups of the dispatch write the tile's input rows. Such rows may only be loaded through
// coherent(device) pointers, never as an MPP tensor, whose sources exclude them.
template <class Input> constant constexpr bool kCoherentInput = is_same_v<Input, device coherent(device) bfloat *>;
// `rows` as rows of T, coherent where `rows` is. A cast that names a plain type drops the qualifier silently, and a GPU
// of two dies then reads stale values.
template <class T, class S> inline device const T *input_cast(device const S *rows) {
  return reinterpret_cast<device const T *>(rows);
}
template <class T, class S> inline device coherent(device) const T *input_cast(device coherent(device) const S *rows) {
  return reinterpret_cast<device coherent(device) const T *>(rows);
}
// The column tile: a GEMV of few rows in registers, a lane an output column. Includers set
// `#pragma clang fp reassociate(off)` first.

// On Apple9, matmul2d carries its FP32 accumulator through consecutive
// groups of 32. Keep that order for sparse experts too. A separate sum
// per group changes the rounding when an expert gets a third route.
// Short Qwen prompts and the final prompt head use the original per-group sums.
template <class F, ushort Rows, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                            device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                            thread float (&sums)[Rows], bool grouped = false) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  float totals[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) totals[r] = 0.0f;
  typename F::Payload w =
      F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];   // v[i]: elements 4i..4i+3 of the group
    dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                          [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                            v[c] = lo;
                            v[4 + c] = hi;
                          });
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      const auto xr = input_cast<uint4>(row_at(r) + g * 32);
      float sum = grouped ? 0.f : totals[r];
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      totals[r] = grouped ? totals[r] + sum : sum;
    }
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = totals[r];
}
using namespace mpp::tensor_ops;

// Staged tiles: dequantize the weights into a half stage and multiply it.
// Includers set `#pragma clang fp reassociate(off)` first.

constant constexpr uint kStagedSimdgroupStage = 2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
constant constexpr uint kStagedStages = GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS * kStagedSimdgroupStage;

// For coherent inputs the second weight stage holds the left operand instead.
template <ushort Rows, ushort Cols, ushort KS>
inline auto staged_left(threadgroup half *stage) {
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> a(
      reinterpret_cast<threadgroup bfloat *>(stage + KS * Cols), dextents<int, 2>{KS, Rows}, array<int, 2>{1, KS});
  return a.slice<KS, Rows>(0, 0);
}

// Build the tensor once, outside the step loop: built in each step, it stalled an Apple11 GPU under shader validation.
struct staged_coherent_input {};
template <ushort Rows, class Input> inline auto staged_input(Input input, uint input_size) {
  if constexpr (kCoherentInput<Input>) return staged_coherent_input{};
  else return tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
}

// Zeroed by the caller: a returned cooperative tensor loses its initial values on Apple9.
template <ushort Rows, ushort Cols, ushort KS, class Input>
inline auto staged_accumulator(Input input, uint input_size, threadgroup half *stage) {
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0);
  if constexpr (kCoherentInput<Input>) {
    using A = decltype(staged_left<Rows, Cols, KS>(stage));
    return operation.template get_destination_cooperative_tensor<A, decltype(b0), float>();
  } else {
    auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
    auto a0 = a.template slice<KS, Rows>(0, 0);
    return operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  }
}
template <class Acc> inline void gguf_zero(thread Acc &acc) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
}
// fn(row, column, value) for every element of a tile's destination.
template <class Acc, class Fn> inline void gguf_elements(thread Acc &acc, Fn fn) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    fn(uint(index[1]), uint(index[0]), float(acc[i]));
  }
}

// Walks steps [step_begin, step_end) from step_first, wrapping: step(s, next, more, buffer) runs step s on stage
// `buffer` and preloads `next` when `more`.
template <class Step>
__attribute__((always_inline)) inline void gguf_staged_walk(uint step_begin, uint step_end, uint step_first, Step step) {
  uint walked = 0;
  for (uint run = 0; run < 2; ++run) {
    const uint from = run ? step_begin : step_first, to = run ? step_first : step_end;
    for (uint s = from; s < to; ++s, ++walked)
      step(s, s + 1 < to ? s + 1 : step_begin, walked + 1 < step_end - step_begin, walked & 1);
  }
}
// gguf_staged_walk, with a plain loop for a walk that does not wrap.
template <class Step>
__attribute__((always_inline)) inline void gguf_staged_tile_walk(uint step_begin, uint step_end, uint step_first,
                                                                Step step) {
  if (step_first == step_begin) {
    for (uint s = step_begin; s < step_end; ++s) step(s, s + 1, s + 1 < step_end, s & 1);
    return;
  }
  gguf_staged_walk(step_begin, step_end, step_first, step);
}

// The staged tile loop without the store. Threads that run no matmuls still stage and meet every barrier.
// input_rows bounds the rows of a coherent input that each step stages, the rest zero.
template <class F, ushort Rows, ushort Cols, ushort KS, ushort Threads, class Acc, size_t InputRows = Rows, class Input>
inline void gguf_staged_steps(Input input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size,
                              uint output_origin, threadgroup half *stage, threadgroup half2 *tl, uint thread_index,
                              uint step_begin, uint step_end, uint step_first, bool matmuls, thread Acc &acc,
                              extents<int, InputRows> input_rows = {}) {
  static_assert(kCoherentInput<Input> || InputRows == Rows, "only a coherent input stages fewer than Rows rows");
  constexpr ushort GPS = KS / 32, Items = Cols * GPS, IPT = (Items + Threads - 1) / Threads;
  auto a = staged_input<Rows>(input, input_size);
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = output_origin / QUANT_TILE_ROWS, plane_row = output_origin % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0), b1 = bt1.slice<KS, Cols>(0, 0);
  // Per item: the payload of the step it stages next and that step's meta unit.
  typename F::Payload packed[IPT]; typename F::Meta hdr[IPT];
#pragma unroll
  for (ushort it = 0; it < IPT; ++it) {
    const uint item = thread_index + it * Threads; const bool live = item < Items;
    const uint col = live ? item % Cols : 0, gi = live ? item / Cols : 0;
    const ulong g = ulong(step_first) * GPS + gi;
    if (live && step_begin < step_end) packed[it] = F::load(tw0 + (g * QUANT_TILE_ROWS + col) * F::P0, tw1 + (g * QUANT_TILE_ROWS + col) * F::P1);
    hdr[it] = F::loadMeta(tmeta + (ulong(g / F::MetaGroups) * QUANT_TILE_ROWS + col) * F::MetaBytes);
  }
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    threadgroup half *buf = kCoherentInput<Input> ? stage : stage + buffer * (KS * Cols);
    if constexpr (kCoherentInput<Input>) {
      static_assert(Threads == 32 && KS == 32 && Rows <= Cols, "one input tile fits the second stage");
      // Four lanes copy one row. Zero the tail without reading the next expert.
      auto left = reinterpret_cast<threadgroup uint4 *>(stage + KS * Cols);
      auto source = reinterpret_cast<device coherent(device) const uint4 *>(input + step * KS);
      const uint col = thread_index % 4;
#pragma unroll
      for (uint row = thread_index / 4; row < Rows; row += 8)
        left[row * 4 + col] = row < uint(input_rows.extent(0)) ? source[ulong(row) * (input_size / 8) + col] : uint4(0);
    }
#pragma unroll
    for (ushort it = 0; it < IPT; ++it) {
      const uint item = thread_index + it * Threads; if (item >= Items) break;
      const uint col = item % Cols, gi = item / Cols, g = step * GPS + gi;
      dequant32<F, (Rows >= 32)>(packed[it], hdr[it], g % F::MetaGroups, tl, buf + col * KS + gi * 32);
    }
    if constexpr (Threads == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    if (more) {
#pragma unroll
      for (ushort it = 0; it < IPT; ++it) {
        const uint item = thread_index + it * Threads; if (item >= Items) break;
        const uint col = item % Cols, gi = item / Cols; const ulong g = ulong(next) * GPS + gi;
        packed[it] = F::load(tw0 + (g * QUANT_TILE_ROWS + col) * F::P0, tw1 + (g * QUANT_TILE_ROWS + col) * F::P1);
        const uint unit = uint(g / F::MetaGroups);
        if (unit != (step * GPS + gi) / F::MetaGroups)
          hdr[it] = F::loadMeta(tmeta + (ulong(unit) * QUANT_TILE_ROWS + col) * F::MetaBytes);
      }
    }
    if (matmuls) {
      if constexpr (kCoherentInput<Input>) {
        auto left = staged_left<Rows, Cols, KS>(stage);
        operation.run(left, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
        if (buffer) operation.run(a_slice, b1, acc); else operation.run(a_slice, b0, acc);
      }
    }
  };
  gguf_staged_tile_walk(step_begin, step_end, step_first, run_step);
}

template <class F, ushort Rows, ushort Cols, ushort KS, class Acc, size_t InputRows = Rows, class Input>
inline void staged_accumulate(Input input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size, uint output_origin,
                     threadgroup half *stage, threadgroup half2 *tl, uint simd_lane, uint step_begin, uint step_end,
                     uint step_first, thread Acc &acc, extents<int, InputRows> input_rows = {}) {
  gguf_staged_steps<F, Rows, Cols, KS, 32>(input, w0, w1, meta, input_size, output_origin, stage, tl, simd_lane, step_begin,
                                           step_end, step_first, true, acc, input_rows);
  simdgroup_barrier(mem_flags::mem_threadgroup);   // the stage may be reused by a following accumulate
}
