// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/{abi/MessageGate.h,
// abi/BlockResidualMix.h, kernels/common/message_gate.h,
// kernels/shared/{message_gate,block_residual_mix}.metal}.
// BQEngine changes: fixed Inkling stack, compact BF16 gate weights,
// two-dimensional dispatches and existing FP32 residual buffers.
// See README.md and THIRD_PARTY_NOTICES.

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
constant constexpr float kRmsEpsilon = 1e-6f;
#define MESSAGE_GATE_MAXIMUM_GATES 3u
#define MESSAGE_GATE_MESSAGES 4u
#define MESSAGE_GATE_MESSAGE_STATES 2u
#define MESSAGE_GATE_RANK 64u
// The inputs of a part of the down projection, of x's or of the message's alone.
#define MESSAGE_GATE_PART_INPUTS 128u
#define MESSAGE_GATE_MAXIMUM_PARTS 36u
// A row's columns are whole workers and whole float4s of pieces.
#define MESSAGE_GATE_WORKER_COLUMNS 96u
#define MESSAGE_GATE_MAXIMUM_WORKERS 24u
#define MESSAGE_GATE_PIECE_COLUMNS 32u
#define MESSAGE_GATE_MAXIMUM_PIECES 72u
#define MESSAGE_GATE_ROW_COLUMNS 384u

// Each message's coefficients (softmax weight times inverse RMS of a state) and inverse RMS, and the inverse RMS of
// each mixed input in its query's slot.
struct MessageGateRow {
  float coefficients[MESSAGE_GATE_MESSAGES][MESSAGE_GATE_MESSAGE_STATES];
  float message_inverse[MESSAGE_GATE_MESSAGES];
  float input_inverse[MESSAGE_GATE_MESSAGES];
};

static_assert(sizeof(MessageGateRow) == 64, "a row's gate scalars are 64 bytes on both sides");

// Gate g takes the mixed input inputs[g] and the message messages[g]; `hidden` is whole runs of
// MESSAGE_GATE_ROW_COLUMNS, and x_stride and state_plane count values.
struct MessageGateParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t gates;
  uint32_t x_stride;
  uint32_t state_plane;
  uint32_t splits;
  uint32_t slices;
  uint32_t inputs[MESSAGE_GATE_MAXIMUM_GATES];
  uint32_t messages[MESSAGE_GATE_MAXIMUM_GATES];
};

static_assert(sizeof(MessageGateParams) == 52, "message gate parameters are 52 bytes on both sides");
#define BLOCK_RESIDUAL_MIX_THREADS 576u
#define BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN 2304u
// Four blocks' inputs and the current rows; an attention's q, k and v queries.
#define BLOCK_RESIDUAL_MIX_MAXIMUM_STATES 5u
#define BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES 3u

// Row r's stack state s is at value s * stack_plane + r * hidden; `scale` is hidden^-1/2.
struct BlockResidualMixParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t stack;
  uint32_t queries;
  uint32_t stack_plane;
  uint32_t message_plane;
  float scale;
};

static_assert(sizeof(BlockResidualMixParams) == 28, "block residual mix parameters are 28 bytes on both sides");
// Shared by both forms of the message gates (metal/abi/MessageGate.h).

template <typename T> inline T message_gate_pick(uint g, T first, T second, T third) {
  return g == 0 ? first : g == 1 ? second : third;
}

// The input parts [x, y) that split `split` of a down projection takes.
inline uint2 message_gate_parts(constant MessageGateParams &p, uint split) {
  const uint parts = 2 * p.hidden / MESSAGE_GATE_PART_INPUTS;
  return uint2(split * parts, (split + 1) * parts) / p.splits;
}

// x's inverse RMS, and the message's coefficients times its own.
struct MessageGateScales {
  float input;
  float2 message;
};
inline MessageGateScales message_gate_scales(device const MessageGateRow *rows, uint row,
                                             constant MessageGateParams &p, uint g) {
  device const MessageGateRow &of = rows[row];
  const uint m = p.messages[g];
  return {of.input_inverse[p.inputs[g]], float2(of.coefficients[m][0], of.coefficients[m][1]) * of.message_inverse[m]};
}
template <typename Values> inline Values message_gate_mix(float2 by, Values earlier, Values later) {
  return fma(by.x, earlier, by.y * later);
}
inline float2 message_gate_coefficients(device const MessageGateRow *rows, uint row, constant MessageGateParams &p,
                                        uint g) {
  return float2(rows[row].coefficients[p.messages[g]][0], rows[row].coefficients[p.messages[g]][1]);
}

// (1 - tanh(forget)) x + tanh(gain) m as 2 / a and 1 - 2 / b, a = 1 + exp(2 forget),
// b = 1 + exp(2 gain), without cancellation; both are at their fp32 limits past +-20.
template <typename Values> inline Values message_gated(Values forget, Values gain, Values x, Values m) {
  const Values a = 1.0f + exp(clamp(2.0f * forget, -40.0f, 40.0f)), b = 1.0f + exp(clamp(2.0f * gain, -40.0f, 40.0f));
  const Values twice = 2.0f / (a * b);
  return fma(twice * b, x, fma(-twice, a, 1.0f) * m);
}

// A row's first slot of squares then takes its inverse RMS.
template <uint Rows> struct MessageGateShared {
  alignas(16) bfloat ranks[Rows][MESSAGE_GATE_RANK];
  alignas(16) float squares[Rows][MESSAGE_GATE_MAXIMUM_PIECES];
  uint arrival;
};

// Sums the splits in split order; the caller's barrier must follow. Loads are issued in batches.
template <uint Rows>
__attribute__((always_inline)) inline void message_gate_stage_ranks(device const float *sums,
                                                                    constant MessageGateParams &p, uint g, uint first,
                                                                    uint live, uint tid, uint threads,
                                                                    threadgroup MessageGateShared<Rows> &shared) {
  constexpr uint Quads = MESSAGE_GATE_RANK / 4, Batch = 6;
  for (uint i = tid; i < live * Quads; i += threads) {
    const uint row = i / Quads, quad = i % Quads;
    const auto of = [&](uint split) __attribute__((always_inline)) {
      return split < p.splits
                 ? reinterpret_cast<device const float4 *>(
                       sums + (ulong(split * p.gates + g) * p.rows + first + row) * MESSAGE_GATE_RANK)[quad]
                 : float4(0.0f);
    };
    float4 sum = 0.0f;
    for (uint from = 0; from < p.splits; from += Batch) {
      const float4 a = of(from), b = of(from + 1), c = of(from + 2), d = of(from + 3), e = of(from + 4),
                   f = of(from + 5);
      sum = ((((((sum + a) + b) + c) + d) + e) + f);
    }
    reinterpret_cast<threadgroup bfloat4 *>(shared.ranks[row])[quad] = bfloat4(sum);
  }
}

// Adds every fourth piece in column order, then the four sums.
template <class Quads> inline float message_gate_inverse(Quads squares, uint hidden) {
  static_assert(MESSAGE_GATE_ROW_COLUMNS % (4 * MESSAGE_GATE_PIECE_COLUMNS) == 0, "a row's pieces are whole float4s");
  float4 total = 0.0f;
  for (uint i = 0; i < hidden / (4 * MESSAGE_GATE_PIECE_COLUMNS); ++i) total += float4(squares[i]);
  return rsqrt(fma(((total.x + total.y) + total.z) + total.w, 1.0f / hidden, kRmsEpsilon));
}

// Offsets of a tile's values, squares and counter.
struct MessageGateTile {
  ulong values;
  uint squares;
  uint index;
};
inline MessageGateTile message_gate_tile(constant MessageGateParams &p, uint g, uint tile, uint tile_rows) {
  const uint index = g * ((p.rows + tile_rows - 1) / tile_rows) + tile;
  return {ulong(index) * tile_rows * p.hidden, index * tile_rows * MESSAGE_GATE_MAXIMUM_PIECES, index};
}

// The slice that arrives last writes the tile's rows through the weighted RMS norm.
template <uint Rows>
__attribute__((always_inline)) inline void message_gate_finish(
    device coherent(device) float *values, device coherent(device) float *squares, device atomic_uint *counter,
    device const float *norm, device bfloat *output, constant MessageGateParams &p, uint live, uint tid, uint threads,
    threadgroup MessageGateShared<Rows> &shared) {
  if (!split_arrive_last(counter, p.slices, tid, &shared.arrival)) return;
  for (uint r = tid; r < live; r += threads)
    shared.squares[r][0] = message_gate_inverse(
        reinterpret_cast<device coherent(device) float4 *>(squares + r * MESSAGE_GATE_MAXIMUM_PIECES), p.hidden);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint quads = p.hidden / 4;
  for (uint i = tid; i < live * quads; i += threads) {
    const float4 value = *reinterpret_cast<device coherent(device) float4 *>(values + 4 * i);
    reinterpret_cast<device bfloat4 *>(output)[i] =
        bfloat4((value * shared.squares[i / quads][0]) * *reinterpret_cast<device const float4 *>(norm + 4 * (i % quads)));
  }
  split_release(counter, tid);
}

// Only boundary rows survive the next residual addition. Slots 5 and 6
// retain the two incoming message states for the whole pass.
kernel void ink_boundary(device const float4 *hidden [[buffer(0)]],device bfloat4 *stack [[buffer(1)]],
                         constant uint *p [[buffer(15)]],uint i [[thread_position_in_grid]]) {
  stack[p[0]*576*p[1]+i]=bfloat4(hidden[i]);
}
kernel void ink_next_pass(device float4 *hidden [[buffer(0)]],device const float4 *first [[buffer(1)]],
                          device bfloat4 *stack [[buffer(2)]], constant uint *p [[buffer(15)]],
                          uint i [[thread_position_in_grid]]) {
  uint stride=p[0]*576;
  stack[5*stride+i]=stack[2*stride+i];
  stack[6*stride+i]=bfloat4(hidden[i]);
  hidden[i]=first[i];
}
// Block residual mixes (metal/abi/BlockResidualMix.h): a threadgroup a row, a thread a quad of its columns. The quads
// are named fields, not arrays: shader validation loses thread memory that lives across a barrier.
#define MIX_INLINE __attribute__((always_inline)) inline
constant constexpr uint kMixSimdgroups = BLOCK_RESIDUAL_MIX_THREADS / 32;
constant constexpr uint kStates = BLOCK_RESIDUAL_MIX_MAXIMUM_STATES;
constant constexpr uint kQueries = BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES;
constant constexpr uint kMessages = MESSAGE_GATE_MESSAGES, kMessageStates = MESSAGE_GATE_MESSAGE_STATES;
static_assert(4 * BLOCK_RESIDUAL_MIX_THREADS >= BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN, "a thread a quad of columns");
static_assert(kMixSimdgroups <= 32, "a slot's partials are a lane's each");
static_assert(kQueries + kMessages <= kMixSimdgroups, "a query's softmax is a simdgroup's");

// The current row sits in the last slot whatever the stack's size.
static_assert(kStates == 5, "a mix's states are the fields of MixStates");
constant constexpr uint kCurrent = kStates - 1;
struct MixStates {
  float4 stack0, stack1, stack2, stack3, current;
  uint stack;
  template <class State> __attribute__((always_inline)) void each(State state) const thread {
    if (stack > 0) state(0u, stack0);
    if (stack > 1) state(1u, stack1);
    if (stack > 2) state(2u, stack2);
    if (stack > 3) state(3u, stack3);
    state(kCurrent, current);
  }
};
// Zeros for a thread past the row's columns.
template <class Value>
MIX_INLINE float4 mix_quad(device const Value *row, constant BlockResidualMixParams &p, uint quad) {
  return quad < p.hidden / 4 ? float4(*reinterpret_cast<device const vec<Value, 4> *>(row + 4 * quad)) : float4(0.0f);
}
MIX_INLINE MixStates mix_states(device const bfloat *stack, float4 current, constant BlockResidualMixParams &p,
                                uint quad) {
  const auto plane = [&](uint s) __attribute__((always_inline)) {
    return s < p.stack ? mix_quad(stack + ulong(s) * p.stack_plane, p, quad) : float4(0.0f);
  };
  return {plane(0), plane(1), plane(2), plane(3), current, p.stack};
}

// The previous pass's states, which a gated layer's messages mix.
static_assert(kMessageStates == 2, "a message's states are the fields of MessageStates");
struct MessageStates {
  float4 earlier, later;
  template <class State> __attribute__((always_inline)) void each(State state) const thread {
    state(0u, earlier);
    state(1u, later);
  }
};

static_assert(kQueries == 3, "a mix's outputs are the fields of MixOutputs");
struct MixOutputs {
  float4 output0, output1, output2;
  template <class Output> __attribute__((always_inline)) void each(uint queries, Output output) thread {
    output(0u, output0);
    if (queries > 1) output(1u, output1);
    if (queries > 2) output(2u, output2);
  }
};

// partials: each state's squares, then query q's dot with state s at States (1 + q) + s, a partial a simdgroup.
// coefficients: softmax weight times the state's inverse RMS.
template <uint States, uint Queries> struct MixShared {
  float partials[States * (1 + Queries)][kMixSimdgroups];
  float coefficients[Queries][States];
};
// mix_total is valid past the barrier after the partials, a simdgroup's partial a lane.
MIX_INLINE void mix_partial(threadgroup float *slot, float value, uint lane, uint sg) {
  const float partial = simd_sum(value);
  if (lane == 0) slot[sg] = partial;
}
MIX_INLINE float mix_total(threadgroup const float *slot, uint lane) {
  return simd_sum(lane < kMixSimdgroups ? slot[lane] : 0.0f);
}
MIX_INLINE float mix_inverse(threadgroup const float *slot, uint hidden, uint lane) {
  return rsqrt(fma(mix_total(slot, lane), 1.0f / hidden, kRmsEpsilon));
}

template <uint Slots, uint Queries, class States>
MIX_INLINE void mix_sums(thread const States &states, device const float *weights, uint queries,
                         constant BlockResidualMixParams &p, uint quad, uint lane, uint sg,
                         threadgroup MixShared<Slots, Queries> &shared) {
  states.each([&](uint s, float4 x) __attribute__((always_inline)) {
    mix_partial(shared.partials[s], dot(x, x), lane, sg);
  });
#pragma unroll
  for (uint q = 0; q < Queries; ++q)
    if (q < queries) {
      const float4 w = mix_quad(weights + ulong(q) * p.hidden, p, quad);
      states.each([&](uint s, float4 x) __attribute__((always_inline)) {
        mix_partial(shared.partials[Slots * (1 + q) + s], dot(w, x), lane, sg);
      });
    }
}
// Past the barrier after mix_sums: the softmax of the scaled scores, a score a state's dot times its inverse RMS.
template <uint Slots, uint Queries, class States>
MIX_INLINE void mix_coefficients(thread const States &states, uint q, constant BlockResidualMixParams &p, uint lane,
                                 threadgroup MixShared<Slots, Queries> &shared) {
  float inverse[Slots], weight[Slots], maximum = -INFINITY, total = 0.0f;
  states.each([&](uint s, float4) __attribute__((always_inline)) {
    inverse[s] = mix_inverse(shared.partials[s], p.hidden, lane);
    weight[s] = mix_total(shared.partials[Slots * (1 + q) + s], lane) * inverse[s] * p.scale;
    maximum = max(maximum, weight[s]);
  });
  states.each([&](uint s, float4) __attribute__((always_inline)) {
    weight[s] = exp(weight[s] - maximum);
    total += weight[s];
  });
  states.each([&](uint s, float4) __attribute__((always_inline)) {
    if (lane == s) shared.coefficients[q][s] = weight[s] / total * inverse[s];
  });
}
// Past the barrier after the coefficients.
template <uint Slots, uint Queries, class States>
MIX_INLINE float4 mix_output(thread const States &states, uint q, threadgroup const MixShared<Slots, Queries> &shared) {
  float4 sum = 0.0f;
  states.each([&](uint s, float4 x) __attribute__((always_inline)) { sum = fma(shared.coefficients[q][s], x, sum); });
  return sum;
}

using MixRow = MixShared<kStates, kQueries>;
using MessageRow = MixShared<kMessageStates, kMessages>;

MIX_INLINE void mix_norm_row(thread const MixStates &states, device const float *queries, device const float *norm0,
                             device const float *norm1, device const float *norm2, device bfloat *row0,
                             device bfloat *row1, device bfloat *row2, constant BlockResidualMixParams &p, uint quad,
                             uint lane, uint sg, threadgroup MixRow &shared) {
  mix_sums(states, queries, p.queries, p, quad, lane, sg, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.queries) mix_coefficients(states, sg, p, lane, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  MixOutputs outputs{};
  outputs.each(p.queries, [&](uint q, thread float4 &output) __attribute__((always_inline)) {
    output = mix_output(states, q, shared);
    mix_partial(shared.partials[q], dot(output, output), lane, sg);
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  outputs.each(p.queries, [&](uint q, thread float4 &output) __attribute__((always_inline)) {
    const float inverse = mix_inverse(shared.partials[q], p.hidden, lane);
    if (quad >= p.hidden / 4) return;
    device const float *norm = q == 0 ? norm0 : q == 1 ? norm1 : norm2;
    device bfloat *row = q == 0 ? row0 : q == 1 ? row1 : row2;
    *reinterpret_cast<device bfloat4 *>(row + 4 * quad) =
        bfloat4((output * inverse) * *reinterpret_cast<device const float4 *>(norm + 4 * quad));
  });
}

// Outputs as fp32 rows [queries][hidden], their squares' partials in the query's slot.
MIX_INLINE void mix_gate_outputs(thread const MixStates &states, device float *output, constant BlockResidualMixParams &p,
                                 uint quad, uint lane, uint sg, threadgroup MixRow &shared) {
#pragma unroll
  for (uint q = 0; q < kQueries; ++q)
    if (q < p.queries) {
      const float4 value = mix_output(states, q, shared);
      if (quad < p.hidden / 4) *reinterpret_cast<device float4 *>(output + q * p.hidden + 4 * quad) = value;
      mix_partial(shared.partials[q], dot(value, value), lane, sg);
    }
}
// Past the barrier after mix_gate_outputs: a simdgroup a query.
MIX_INLINE void mix_gate_inverse(device MessageGateRow &row, constant BlockResidualMixParams &p, uint lane, uint sg,
                                 threadgroup const MixRow &shared) {
  if (sg >= p.queries) return;
  const float inverse = mix_inverse(shared.partials[sg], p.hidden, lane);
  if (lane == 0) row.input_inverse[sg] = inverse;
}
MIX_INLINE void mix_gate_row(thread const MixStates &states, device const float *queries, device float *output,
                             device MessageGateRow &row, constant BlockResidualMixParams &p, uint quad, uint lane,
                             uint sg, threadgroup MixRow &shared) {
  mix_sums(states, queries, p.queries, p, quad, lane, sg, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.queries) mix_coefficients(states, sg, p, lane, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_outputs(states, output, p, quad, lane, sg, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_inverse(row, p, lane, sg, shared);
}

// Each query's output through its weighted RMS norm into bf16 rows. Unused norm and output slots bind the first.
kernel void block_residual_mix_norm(device const bfloat *stack [[buffer(0)]],
                                    device const float *current [[buffer(1)]],
                                    device const float *queries [[buffer(2)]], device const float *norm0 [[buffer(3)]],
                                    device const float *norm1 [[buffer(4)]], device const float *norm2 [[buffer(5)]],
                                    device bfloat *output0 [[buffer(6)]], device bfloat *output1 [[buffer(7)]],
                                    device bfloat *output2 [[buffer(8)]], constant BlockResidualMixParams &p [[buffer(15)]],
                                    uint row [[threadgroup_position_in_grid]], uint quad [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const MixStates states = mix_states(stack + at, mix_quad(current + at, p, quad), p, quad);
  mix_norm_row(states, queries, norm0, norm1, norm2, output0 + at, output1 + at, output2 + at, p, quad, lane, sg, shared);
}

// Each query's output as fp32 rows [rows][queries][hidden] and its inverse RMS, both read by the layer's message gates.
kernel void block_residual_mix(device const bfloat *stack [[buffer(0)]], device const float *current [[buffer(1)]],
                               device const float *queries [[buffer(2)]], device float *output [[buffer(3)]],
                               device MessageGateRow *gates [[buffer(4)]], constant BlockResidualMixParams &p [[buffer(15)]],
                               uint row [[threadgroup_position_in_grid]], uint quad [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const MixStates states = mix_states(stack + at, mix_quad(current + at, p, quad), p, quad);
  mix_gate_row(states, queries, output + at * p.queries, gates[row], p, quad, lane, sg, shared);
}

// block_residual_mix, and in the same passes the messages: the previous pass's two states (planes p.message_plane
// values apart) mixed by each of `message_queries`.
kernel void block_residual_mix_messages(
    device const bfloat *stack [[buffer(0)]], device const float *current [[buffer(1)]],
    device const float *queries [[buffer(2)]], device float *output [[buffer(3)]],
    device MessageGateRow *gates [[buffer(4)]], device const bfloat *previous [[buffer(5)]],
    device const float *message_queries [[buffer(6)]], constant BlockResidualMixParams &p [[buffer(15)]],
    uint row [[threadgroup_position_in_grid]], uint quad [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  threadgroup MessageRow messages;
  previous += 5 * p.stack_plane;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const MixStates states = mix_states(stack + at, mix_quad(current + at, p, quad), p, quad);
  const MessageStates sources{mix_quad(previous + at, p, quad), mix_quad(previous + p.message_plane + at, p, quad)};
  // The simdgroups past the mix's queries' take a message each.
  const uint message = sg - kQueries;
  mix_sums(states, queries, p.queries, p, quad, lane, sg, shared);
  mix_sums(sources, message_queries, kMessages, p, quad, lane, sg, messages);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.queries) mix_coefficients(states, sg, p, lane, shared);
  if (message < kMessages) mix_coefficients(sources, message, p, lane, messages);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_outputs(states, output + at * p.queries, p, quad, lane, sg, shared);
#pragma unroll
  for (uint m = 0; m < kMessages; ++m) {
    const float4 value = mix_output(sources, m, messages);
    mix_partial(messages.partials[m], dot(value, value), lane, sg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_inverse(gates[row], p, lane, sg, shared);
  if (message >= kMessages) return;
  const float inverse = mix_inverse(messages.partials[message], p.hidden, lane);
  if (lane != 0) return;
  gates[row].message_inverse[message] = inverse;
#pragma unroll
  for (uint s = 0; s < kMessageStates; ++s) gates[row].coefficients[message][s] = messages.coefficients[message][s];
}
// The message gates (metal/abi/MessageGate.h) on simdgroup float 8x8 MMA. A step's MMA j multiplies inputs 8 i + j.
// What a lane holds across a barrier are named fields, not arrays, which shader validation has lost.
#define GATE_INLINE __attribute__((always_inline)) inline
constant constexpr uint kDownThreads = 32 * (MESSAGE_GATE_RANK / 8);
// Inputs per step of the down projection; a staged row is padded by 8 so that a fragment's rows start in other banks.
constant constexpr uint kStep = 64, kPartSteps = MESSAGE_GATE_PART_INPUTS / kStep, kStageStride = kStep + 8;

struct GateEight {
  float4 low, high;
  GATE_INLINE float operator[](uint i) const thread { return i < 4 ? low[i] : high[i - 4]; }
};
template <typename Weight> GATE_INLINE GateEight gate_eight(device const Weight *values) {
  device const vec<Weight, 4> *quads = reinterpret_cast<device const vec<Weight, 4> *>(values);
  return {float4(quads[0]), float4(quads[1])};
}
GATE_INLINE GateEight gate_eight(threadgroup const bfloat *values) {
  threadgroup const bfloat4 *quads = reinterpret_cast<threadgroup const bfloat4 *>(values);
  return {float4(quads[0]), float4(quads[1])};
}

template <class Each> struct GateFragments {
  Each first, second;
  template <class Run> GATE_INLINE void each(uint rows, uint live, Run run) thread {
    run(0u, first);
    if (rows > 8 && live > 8) run(1u, second);
  }
};

// A tile's rank values, into `sums` [split][gate][row][rank]: simdgroup s computes [8 s, 8 s + 8), and the threads
// stage the inputs a step ahead, two stages alternating. Grid: (gates, tiles, splits).
struct GateSums {
  float2 even, odd, total;
};

// Contiguous [down, forget, gain] for each of Q, K, V and FFN.
constant constexpr uint kGateWindow = 4 * 64 * 2304;
kernel void ink_gate_down(device const float *x [[buffer(0)]], device const bfloat *states [[buffer(1)]],
                          device const MessageGateRow *rows [[buffer(2)]], device const bfloat *weights [[buffer(3)]],
                          device float *sums [[buffer(4)]], constant MessageGateParams &p [[buffer(15)]],
                          uint2 pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
  using Weight = bfloat;
  const uint3 group(pos.x % p.gates, pos.y, pos.x / p.gates);
  states += 5 * p.state_plane;
  constexpr uint Rows = 16;
  static_assert(Rows * kStep / 8 <= kDownThreads, "a thread stages at most a run of 8 inputs a step");
  threadgroup bfloat stages[2][Rows * kStageStride];
  const uint g = group.x, first = group.y * Rows;
  if (g >= p.gates || first >= p.rows || group.z >= p.splits) return;
  const uint live = min(Rows, p.rows - first);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  // Row tid / 8's inputs from 8 (tid % 8).
  const bool stages_run = tid < Rows * kStep / 8;
  const uint r = tid / 8, k = 8 * (tid % 8), row = first + min(r, live - 1);
  const MessageGateScales scales = message_gate_scales(rows, row, p, g);
  device const float4 *own =
      reinterpret_cast<device const float4 *>(x + ulong(row) * p.x_stride + p.inputs[g] * p.hidden + k);
  device const bfloat4 *earlier = reinterpret_cast<device const bfloat4 *>(states + ulong(row) * p.hidden + k),
                       *later = earlier + p.state_plane / 4;
  const uint half_steps = p.hidden / kStep;
  const auto stage = [&](uint step) __attribute__((always_inline)) {
    if (!stages_run) return;
    threadgroup bfloat4 *out = reinterpret_cast<threadgroup bfloat4 *>(stages[step % 2] + r * kStageStride + k);
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
      const uint quad = (step < half_steps ? step : step - half_steps) * (kStep / 4) + i;
      out[i] = bfloat4(step < half_steps
                           ? own[quad] * scales.input
                           : message_gate_mix(scales.message, float4(earlier[quad]), float4(later[quad])));
    }
  };
  device const Weight *w0 = weights + kGateWindow * p.messages[g] + ulong(8 * sg + l.fn) * 2 * p.hidden + 8 * l.fm,
                      *w1 = w0 + 2 * p.hidden;
  GateFragments<GateSums> fragments{};
  const uint2 parts = message_gate_parts(p, group.z);
  const uint begin = parts.x * kPartSteps, end = parts.y * kPartSteps;
  stage(begin);
  GateEight next0 = gate_eight(w0 + begin * kStep), next1 = gate_eight(w1 + begin * kStep);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = begin; step < end; ++step) {
    const GateEight b0 = next0, b1 = next1;
    if (step + 1 < end) {
      next0 = gate_eight(w0 + (step + 1) * kStep);
      next1 = gate_eight(w1 + (step + 1) * kStep);
      stage(step + 1);
    }
    fragments.each(Rows, live, [&](uint f, thread GateSums &of) __attribute__((always_inline)) {
      threadgroup const bfloat *a = stages[step % 2] + (8 * f + l.fm) * kStageStride + 8 * l.fn;
      const GateEight low = gate_eight(a), high = gate_eight(a + 8);
#pragma unroll
      for (uint j = 0; j < 8; j += 2) {
        sgmatrix::mma_acc<float>(of.even, float2(low[j], high[j]), float2(b0[j], b1[j]));
        sgmatrix::mma_acc<float>(of.odd, float2(low[j + 1], high[j + 1]), float2(b0[j + 1], b1[j + 1]));
      }
      if (step % kPartSteps == kPartSteps - 1) {
        of.total += of.even + of.odd;
        of.even = of.odd = 0.0f;
      }
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  fragments.each(Rows, live, [&](uint f, thread GateSums &of) __attribute__((always_inline)) {
    if (8 * f + l.fm < live)
      *reinterpret_cast<device float2 *>(sums +
                                         (ulong(group.z * p.gates + g) * p.rows + first + 8 * f + l.fm) * MESSAGE_GATE_RANK +
                                         8 * sg + l.fn) = of.total;
  });
}

// A lane's row of a fragment, a row past the call's being its last. The rank values are read again for each product:
// held, they overflow a thread's registers.
struct GateRow {
  uint row;
  float2 coefficients;
  threadgroup const bfloat *ranks;
  float2 forgets, gains;
  float squares;
};
template <uint Rows>
GATE_INLINE GateFragments<GateRow> gate_rows(device const MessageGateRow *rows,
                                             threadgroup const MessageGateShared<Rows> &shared,
                                             constant MessageGateParams &p, uint g, uint first, uint live,
                                             sgmatrix::Lane l) {
  GateFragments<GateRow> fragments{};
  fragments.each(Rows, live, [&](uint f, thread GateRow &of) __attribute__((always_inline)) {
    const uint row = min(uint(8 * f + l.fm), live - 1);
    of.row = first + row;
    of.coefficients = message_gate_coefficients(rows, of.row, p, g);
    of.ranks = shared.ranks[row] + 8 * l.fn;
  });
  return fragments;
}

// `value(f, its, gated)` takes the lane's two gated values of each fragment.
template <typename Weight> struct GateApply {
  device const float *x;
  device const bfloat *states;
  device const Weight *forget, *gain;
  uint x_stride, hidden, state_plane;
  template <class Value>
  GATE_INLINE void block(thread GateFragments<GateRow> &fragments, uint tile_rows, uint live, uint column,
                         sgmatrix::Lane l, Value value) const thread {
    const uint at = column + l.fn;
    const ulong weight = ulong(at) * MESSAGE_GATE_RANK + 8 * l.fm;
    device const Weight *projections[2] = {forget + weight, gain + weight};
    fragments.each(tile_rows, live, [&](uint, thread GateRow &of) __attribute__((always_inline)) {
      of.forgets = 0.0f;
      of.gains = 0.0f;
    });
#pragma unroll
    for (uint part = 0; part < 4; ++part) {
      const uint from = part % 2 * 4;
      device const vec<Weight, 4> *w = reinterpret_cast<device const vec<Weight, 4> *>(projections[part / 2] + from);
      const float4 w0 = float4(w[0]), w1 = float4(w[MESSAGE_GATE_RANK / 4]);
      fragments.each(tile_rows, live, [&](uint, thread GateRow &of) __attribute__((always_inline)) {
        threadgroup const bfloat4 *ranks = reinterpret_cast<threadgroup const bfloat4 *>(of.ranks + from);
        const float4 low = float4(ranks[0]), high = float4(ranks[2]);
#pragma unroll
        for (uint j = 0; j < 4; ++j)
          sgmatrix::mma_acc<float>(part < 2 ? of.forgets : of.gains, float2(low[j], high[j]), float2(w0[j], w1[j]));
      });
    }
    fragments.each(tile_rows, live, [&](uint f, thread GateRow &of) __attribute__((always_inline)) {
      const float2 xv = *reinterpret_cast<device const float2 *>(x + ulong(of.row) * x_stride + at);
      device const bfloat *state = states + ulong(of.row) * hidden + at;
      const float2 message =
          message_gate_mix(of.coefficients, float2(*reinterpret_cast<device const bfloat2 *>(state)),
                           float2(*reinterpret_cast<device const bfloat2 *>(state + state_plane)));
      const float2 v = message_gated(of.forgets, of.gains, xv, message);
      of.squares += dot(v, v);
      value(f, of, v);
    });
  }
  template <class To>
  GATE_INLINE void piece(thread GateFragments<GateRow> &fragments, uint tile_rows, uint live, uint piece,
                         sgmatrix::Lane l, To to) const thread {
    fragments.each(tile_rows, live, [&](uint f, thread GateRow &of) __attribute__((always_inline)) {
      float sum = of.squares;
      sum += simd_shuffle_xor(sum, 1);
      sum += simd_shuffle_xor(sum, 8);
      if (l.fn == 0) to(8 * f + l.fm, piece, sum);
      of.squares = 0.0f;
    });
  }
};
constant constexpr uint kPieceBlocks = MESSAGE_GATE_PIECE_COLUMNS / 8;

// Gated results precede the 72 square sums of each row in one buffer.
kernel void ink_gate_apply(device const float *x [[buffer(0)]],device const bfloat *states [[buffer(1)]],
   device const MessageGateRow *rows [[buffer(2)]],device const float *sums [[buffer(3)]],
   device const bfloat *weights [[buffer(4)]],device const float *norm0 [[buffer(5)]],
   device const float *norm1 [[buffer(6)]],device const float *norm2 [[buffer(7)]],
   device bfloat *output0 [[buffer(8)]],device bfloat *output1 [[buffer(9)]],device bfloat *output2 [[buffer(10)]],
   device coherent(device) float *gated [[buffer(11)]],device atomic_uint *counters [[buffer(12)]],
   constant MessageGateParams &p [[buffer(15)]],uint2 pos [[threadgroup_position_in_grid]],
   uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]],
   uint lane [[thread_index_in_simdgroup]]) {
  using Weight = bfloat;
  const uint3 group(pos.x % p.gates, pos.y, pos.x / p.gates);
  states += 5 * p.state_plane;
  device coherent(device) float *squares=gated+((p.rows+7)/8)*8*p.gates*p.hidden;
  device const bfloat *forget=weights+kGateWindow*p.messages[group.x]+2*64*2304;
  device const bfloat *gain=forget+64*2304;
  constexpr uint Rows = 8;
  threadgroup MessageGateShared<Rows> shared;
  const uint g = group.x, first = group.y * Rows, piece = group.z * sgs + sg;
  if (g >= p.gates || first >= p.rows || group.z >= p.slices) return;
  const uint live = min(Rows, p.rows - first);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const MessageGateTile tile = message_gate_tile(p, g, group.y, Rows);
  message_gate_stage_ranks(sums, p, g, first, live, 32 * sg + lane, 32 * sgs, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GateFragments<GateRow> fragments = gate_rows<Rows>(rows, shared, p, g, first, live, l);
  const GateApply<Weight> gate{x + p.inputs[g] * p.hidden, states, forget,
                               gain, p.x_stride, p.hidden, p.state_plane};
#pragma unroll
  for (uint block = 0; block < kPieceBlocks; ++block) {
    const uint column = piece * MESSAGE_GATE_PIECE_COLUMNS + 8 * block;
    gate.block(fragments, Rows, live, column, l,
               [&](uint, thread const GateRow &, float2 v) __attribute__((always_inline)) {
                 *reinterpret_cast<device coherent(device) float2 *>(gated + tile.values + l.fm * p.hidden + column + l.fn) = v;
               });
  }
  gate.piece(fragments, Rows, live, piece, l, [&](uint r, uint of, float sum) __attribute__((always_inline)) {
    squares[tile.squares + r * MESSAGE_GATE_MAXIMUM_PIECES + of] = sum;
  });
  message_gate_finish(gated + tile.values, squares + tile.squares, counters + tile.index,
                      message_gate_pick(g, norm0, norm1, norm2),
                      message_gate_pick(g, output0, output1, output2) + ulong(first) * p.hidden, p, live, 32 * sg + lane,
                      32 * sgs, shared);
}

// A tile of 16 rows in one threadgroup, whose gated values stay in registers across the barrier that gathers the rows'
// squares. Grid: (gates, tiles).
static_assert(MESSAGE_GATE_WORKER_COLUMNS == 12 * 8, "a worker's blocks are GateValues' fields");
struct GateValues {
  float4 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3;
  template <class Block> GATE_INLINE void each(Block block) thread {
    block(0u, a0), block(1u, a1), block(2u, a2), block(3u, a3);
    block(4u, b0), block(5u, b1), block(6u, b2), block(7u, b3);
    block(8u, c0), block(9u, c1), block(10u, c2), block(11u, c3);
  }
};
kernel void ink_gate_prefill(device const float *x [[buffer(0)]],device const bfloat *states [[buffer(1)]],
   device const MessageGateRow *rows [[buffer(2)]],device const float *sums [[buffer(3)]],
   device const bfloat *weights [[buffer(4)]],device const float *norm0 [[buffer(5)]],
   device const float *norm1 [[buffer(6)]],device const float *norm2 [[buffer(7)]],
   device bfloat *output0 [[buffer(8)]],device bfloat *output1 [[buffer(9)]],device bfloat *output2 [[buffer(10)]],
   constant MessageGateParams &p [[buffer(15)]],uint2 pos [[threadgroup_position_in_grid]],
   uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]],
   uint lane [[thread_index_in_simdgroup]]) {
  using Weight = bfloat;
  const uint3 group(pos.x % p.gates, pos.y, pos.x / p.gates);
  states += 5 * p.state_plane;
  device const bfloat *forget=weights+kGateWindow*p.messages[group.x]+2*64*2304;
  device const bfloat *gain=forget+64*2304;
  constexpr uint Rows = 16;
  threadgroup MessageGateShared<Rows> shared;
  const uint g = group.x, first = group.y * Rows, columns = sg * MESSAGE_GATE_WORKER_COLUMNS;
  if (g >= p.gates || first >= p.rows) return;
  const uint live = min(Rows, p.rows - first);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  message_gate_stage_ranks(sums, p, g, first, live, 32 * sg + lane, 32 * sgs, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GateFragments<GateRow> fragments = gate_rows<Rows>(rows, shared, p, g, first, live, l);
  const GateApply<Weight> gate{x + p.inputs[g] * p.hidden, states, forget,
                               gain, p.x_stride, p.hidden, p.state_plane};
  GateValues kept{};
  kept.each([&](uint block, thread float4 &values) __attribute__((always_inline)) {
    gate.block(fragments, Rows, live, columns + 8 * block, l,
               [&](uint f, thread const GateRow &, float2 v) __attribute__((always_inline)) {
                 if (f == 0) values.xy = v;
                 else values.zw = v;
               });
    if (block % kPieceBlocks == kPieceBlocks - 1)
      gate.piece(fragments, Rows, live, (columns + 8 * block) / MESSAGE_GATE_PIECE_COLUMNS, l,
                 [&](uint r, uint piece, float sum) __attribute__((always_inline)) { shared.squares[r][piece] = sum; });
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto inverse_of = [&](uint r) __attribute__((always_inline)) {
    return message_gate_inverse(reinterpret_cast<threadgroup const float4 *>(shared.squares[r]), p.hidden);
  };
  const float2 inverse(inverse_of(l.fm), inverse_of(8 + l.fm));
  device const float *norm = message_gate_pick(g, norm0, norm1, norm2);
  device bfloat *output = message_gate_pick(g, output0, output1, output2) + ulong(first) * p.hidden;
  kept.each([&](uint block, thread float4 &values) __attribute__((always_inline)) {
    const uint column = columns + 8 * block + l.fn;
    const float2 weight = *reinterpret_cast<device const float2 *>(norm + column);
    if (l.fm < live)
      *reinterpret_cast<device bfloat2 *>(output + l.fm * p.hidden + column) = bfloat2((values.xy * inverse.x) * weight);
    if (8 + l.fm < live)
      *reinterpret_cast<device bfloat2 *>(output + (8 + l.fm) * p.hidden + column) =
          bfloat2((values.zw * inverse.y) * weight);
  });
}
