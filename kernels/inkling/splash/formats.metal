// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/common/quant_formats.h.
// BQEngine changes: keep only the formats needed for Inkling and the affine draft. See README.md and THIRD_PARTY_NOTICES.

// Decodes one row's group of 32 elements in each weight format, to the values of llama.cpp's dequantize.h (MIT notice
// in THIRD_PARTY_NOTICES). A group is read in chunks: chunk c holds pairs 0, 1, elements 4c..4c+3, and pairs 2, 3,
// elements 16+4c..16+4c+3. A coefficient covers Group elements. Every format has:
//   load(plane0, plane1) -> Payload      loadMeta(meta) -> Meta
//   chunk(Payload, c) -> Chunk           loadChunk(plane0, plane1, c) -> Chunk
//   coef(Meta, j) -> QuantCoef of group j of the meta unit, or with ScaleInChunk coef(Meta, Chunk)
//   coefAt(meta, j), with OwnScales: loads group j's scale bytes alone
// and one element accessor, by Kind, where e0 and e1 are a pair's elements:
//   QuantLinear    codes(Chunk) -> uint4, pair p in component p, e0 at bit 0, e1 at bit 16; s * (code - Zero) + m
//   QuantCodebook  indices(Chunk) -> uint, byte p the pair table's index for pair p; s * table value
//   QuantInt8      values(Chunk) -> uint2, int8 values of pairs 0, 1 (x) and 2, 3 (y); s * int8
//   QuantGrid      words(Chunk) -> uint2, grid words of pairs 0, 1 (x) and 2, 3 (y); s * signed magnitude;
//                  negated(Chunk, p) -> bool2, the signs of pair p
//   QuantFloat8    values(Chunk) -> uint2, E4M3 bytes as QuantInt8's; s * 2^-8 * value, so s carries 2^8
//   QuantFloat16   values(Chunk) -> uint4, laid out as QuantLinear's codes, each a Value (bfloat or half); s * value
// Codebook and int8 formats also have Scale, the narrowest type that holds s exactly.
enum QuantKind : ushort { QuantLinear, QuantCodebook, QuantInt8, QuantGrid, QuantFloat8, QuantFloat16 };

// The E4M3 bytes at bits 0..7 and 16..23 as halves, exactly 2^-8 times their values, subnormals included. NaN
// encodings come out finite; no weight holds one.
inline half2 quant_e4m3_pair(uint pair) { return as_type<half2>(((pair & 0x007F007Fu) << 7) | ((pair & 0x00800080u) << 8)); }
// The same for the four bytes of a word, in byte order.
inline half4 quant_e4m3_word(uint word) {
  const half2 even = quant_e4m3_pair(word & 0x00FF00FFu), odd = quant_e4m3_pair((word >> 8) & 0x00FF00FFu);
  return half4(even.x, odd.x, even.y, odd.y);
}
// 2^(e - 127) for the E8M0 exponent e, times the 2^8 that quant_e4m3_pair's halves lack.
inline float quant_mxfp8_scale(uint e) { return as_type<float>(min(e + 8u, 255u) << 23); }

// x belongs to pairs 0, 1 and y to pairs 2, 3. They must be equal where one coefficient covers 32 elements or more, as
// some kernels then read x alone.
struct QuantCoef {
  float2 s;
  float2 m = float2(0.0f);
};

// F: format id, K: kind, Z: code offset, G: elements per coefficient, InChunk: scales are in every chunk.
#define QUANT_FORMAT(F, K, Z, G, InChunk) QUANT_FORMAT_META(F, K, Z, G, InChunk, false, kQuantFormats[F].meta_bytes)
#define QUANT_FORMAT_OWN_SCALES(F, K, Z, G) QUANT_FORMAT_META(F, K, Z, G, false, true, kQuantFormats[F].meta_bytes)
#define QUANT_FORMAT_META(F, K, Z, G, InChunk, Own, Bytes)                                                           \
  enum : uint { Id = F, P0 = kQuantFormats[F].plane0_bytes, P1 = kQuantFormats[F].plane1_bytes, MetaBytes = Bytes }; \
  enum : ushort { MetaGroups = kQuantFormats[F].meta_groups, Zero = Z, Group = G };                              \
  static constexpr constant QuantKind Kind = K;                                                                  \
  static constexpr constant bool ScaleInChunk = InChunk;                                                         \
  static constexpr constant bool OwnScales = Own

// Two halfwords of at most ten bits, times 2^-24: as halves they convert faster than as integers.
inline float2 quant_low_bits(uint pair) { return float2(as_type<half2>(pair)); }

// One entry per index byte.
constant constexpr uint kQuantPairTableEntries = 256;
// Fills F's pair table if F is a codebook format; every thread of the threadgroup must call it. quant_pair_entries
// has no barrier: fill several tables, then issue one. It returns whether F has a table.
template <class F, class T>
inline bool quant_pair_entries(threadgroup T *table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook)
    for (uint i = thread_index; i < kQuantPairTableEntries; i += threads)
      table[i] = T(float2(F::value(i & 15), F::value(i >> 4)));
  return F::Kind == QuantCodebook;
}
template <class F, class T>
inline void quant_pair_table(threadgroup T *table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook) {
    quant_pair_entries<F>(table, thread_index, threads);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pair p's e0 at bits 4p, e1 at 16 + 4p.
inline uint4 quant_nibble_pairs(uint word) { return (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000F000Fu; }
// Move bit fields into pair order. spread1: bit 2p + i of byte b to 8b + 2p, plus 16 for e1. spread2: the 2-bit field
// at 4p + 2i to 4p, plus 16 for e1.
inline uint quant_spread1(uint bits) { return (bits & 0x5555u) | ((bits & 0xAAAAu) << 15); }
inline uint quant_spread2(uint bits) { return (bits & 0x3333u) | ((bits & 0xCCCCu) << 14); }

// The Q4_K / Q5_K header: s = d * sc, m = -dmin * mn, with group j's 6-bit sc and mn. Take the bytes with shifts:
// indexing a thread-local array by a run-time value is slow.
inline QuantCoef quant_k4_coef(uint4 hdr, ushort j) {
  uint sc, m;
  if (j < 4) {
    const uint sh = 8u * j;
    sc = (hdr.y >> sh) & 63u;
    m = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    m = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const half d = as_type<half>(ushort(hdr.x & 0xFFFF)), dmin = as_type<half>(ushort(hdr.x >> 16));
  return {float2(float(d) * float(sc)), float2(-float(dmin) * float(m))};
}
inline half4 quant_k4_mins(uint4 hdr, bool upper) {
  const uint mn = upper ? ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u) : hdr.z & 0x3F3F3F3Fu;
  return half4(as_type<uchar4>(mn)) * as_type<half>(ushort(hdr.x >> 16));
}

// Bytes 2j and 2j + 1 of 16, in bits 0..15; shifts, as indexing by a run-time value is slow.
inline uint quant_scale_pair(packed_uint4 bytes, ushort j) {
  const uint word = j < 2 ? bytes.x : j < 4 ? bytes.y : j < 6 ? bytes.z : bytes.w;
  return word >> (16u * (j & 1));
}

// Q4_K: plane0 4-bit codes; meta the header, or (s, o) of GGUF_FMT_Q4K_UNIFORM.
template <class Header> struct QuantQ4K {
  QUANT_FORMAT_META(GGUF_FMT_Q4K, QuantLinear, 0, 32, false, false, sizeof(Header));
  struct Payload { uint4 a; }; typedef uint Chunk; typedef Header Meta;
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint4 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device Meta *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) { return *((device uint *)(p0 + 4 * c)); }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q); }
  static QuantCoef coef(Meta hdr, ushort j) {
    if constexpr (metal::is_same<Meta, half2>::value) return {float2(hdr.x), float2(float(hdr.x) * float(hdr.y))};
    else return quant_k4_coef(hdr, j);
  }
};
using FmtQ4K = QuantQ4K<uint4>;
using FmtQ4KUniform = QuantQ4K<half2>;
// Q5_K: plane0 low 4 bits, plane1 the fifth bits (byte c = chunk c); meta as Q4_K.
struct FmtQ5K {
  QUANT_FORMAT(GGUF_FMT_Q5K, QuantLinear, 0, 32, false);
  struct Payload { uint4 a; uint b; }; typedef uint2 Chunk; typedef uint4 Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint4 *)p0), *((device uint *)p1)}; }
  static Meta loadMeta(device uchar *m) { return *((device uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return uint2(w.a[c], quant_spread1(w.b >> (16 * (c >> 1))) >> (8 * (c & 1))); }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) {
    return uint2(*((device uint *)(p0 + 4 * c)), quant_spread1(p1[c]));
  }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4); }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};
// Q6_K: plane0 low 4 bits, plane1 the high 2 bits (halfword c = chunk c); meta 16 int8 scales, then half d.
// value = d * sc * (q - 32) with one scale per 16-group.
struct FmtQ6K {
  QUANT_FORMAT_OWN_SCALES(GGUF_FMT_Q6K, QuantLinear, 32, 16);
  struct Payload { uint4 a; uint2 b; }; typedef uint2 Chunk; struct Meta { packed_uint4 sc; uint d; };
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint4 *)p0), *((device uint2 *)p1)}; }
  static Meta loadMeta(device uchar *m) { Meta r; r.sc = *((device packed_uint4 *)m); r.d = *((device uint *)(m + 16)); return r; }
  static Chunk chunk(Payload w, ushort c) { return uint2(w.a[c], quant_spread2(w.b[c >> 1] >> (16 * (c & 1)))); }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) {
    return uint2(*((device uint *)(p0 + 4 * c)), quant_spread2(*((device ushort *)(p1 + 2 * c))));
  }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4); }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.d & 0xFFFF)));
    const uint pair = quant_scale_pair(mt.sc, j);   // the int8 scales of both 16-groups
    return {float2(d * float(as_type<char>(uchar(pair & 0xFFu))), d * float(as_type<char>(uchar(pair >> 8))))};
  }
  static QuantCoef coefAt(device uchar *m, ushort j) {
    return {float(*((device half *)(m + 16))) * float2(*((device packed_char2 *)(m + 2 * j)))};
  }
};
// IQ4_XS: plane0 codebook indices; meta half d, scales_h, scales_l[4]. value = d * (ls - 32) * codebook.
struct FmtIQ4XS {
  QUANT_FORMAT(GGUF_FMT_IQ4XS, QuantCodebook, 0, 32, false);
  struct Payload { uint4 a; }; typedef uint Chunk; typedef uint2 Meta; typedef float Scale;
  static constexpr half value(uint i) { return half(kIQ4NLValues[i]); }
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint4 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device uint2 *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) { return *((device uint *)(p0 + 4 * c)); }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const half d = as_type<half>(ushort(mt.x & 0xFFFF)); const uint sh = mt.x >> 16;
    const int ls = int((mt.y >> (4 * j)) & 0xF) | int(((sh >> (2 * j)) & 3) << 4);
    return {float2(float(d) * float(ls - 32))};
  }
};
// Q8_0: plane0 int8 values (bytes 8c..8c+7 = chunk c); meta half d per group.
struct FmtQ80 {
  QUANT_FORMAT(GGUF_FMT_Q80, QuantInt8, 0, 32, false);
  struct Payload { uint4 a; uint4 b; }; typedef uint2 Chunk; typedef ushort Meta; typedef half Scale;
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint4 *)p0), *((device uint4 *)(p0 + 16))}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) { const uint4 h = c < 2 ? w.a : w.b; return (c & 1) ? h.zw : h.xy; }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) { return *((device uint2 *)(p0 + 8 * c)); }
  static uint2 values(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};
// Word `word` of a grid: the magnitudes of four elements, a byte each.
template <uint Entries> constexpr uint quant_grid_word(constant const uint32_t (&grid)[Entries], uint word) {
  return grid[word];
}
template <uint Entries> constexpr uint quant_grid_word(constant const uint64_t (&grid)[Entries], uint word) {
  return uint(grid[word / 2] >> (32 * (word % 2)));
}
template <uint Words> struct QuantGridHalves { uint2 words[Words]; };
constexpr uint quant_half_bits(uint magnitude) {
  uint exponent = 0;
  while (magnitude >> (exponent + 1)) ++exponent;
  return magnitude ? (15 + exponent) << 10 | ((magnitude << (10 - exponent)) & 0x3FF) : 0;
}
constexpr uint quant_half_pair(uint bytes) {
  return quant_half_bits(bytes & 0xFF) | quant_half_bits((bytes >> 8) & 0xFF) << 16;
}
template <class Entry, uint Entries>
constexpr QuantGridHalves<Entries * sizeof(Entry) / 4> quant_grid_halves(constant const Entry (&grid)[Entries]) {
  QuantGridHalves<Entries * sizeof(Entry) / 4> halves{};
  for (uint i = 0; i < Entries * sizeof(Entry) / 4; ++i) {
    const uint word = quant_grid_word(grid, i);
    halves.words[i] = uint2(quant_half_pair(word), quant_half_pair(word >> 16));
  }
  return halves;
}
constant constexpr auto kIQ3XXSHalves = quant_grid_halves(kIQ3XXSGrid);
constant constexpr auto kIQ2XXSHalves = quant_grid_halves(kIQ2XXSGrid);
constant constexpr auto kIQ2XSHalves = quant_grid_halves(kIQ2XSGrid);
constant constexpr auto kIQ2SHalves = quant_grid_halves(kIQ2SGrid);
// A grid word's magnitudes as halves, exact, and as bytes.
#define QUANT_GRID(grid)                                                         \
  static uint2 halves(uint word) { return grid##Halves.words[word]; }            \
  static uint bytes(uint word) { return quant_grid_word(grid##Grid, word); }
// The signs of pair p in a sign byte, element i's at bit 2p + i.
inline bool2 quant_byte_signs(uint signs, uint p) { return bool2(signs & (1u << (2 * p)), signs & (2u << (2 * p))); }
// The eight signs of a 7-bit index: its bits, and their parity as bit 7.
inline uint quant_signs7(uint index) { return index | (popcount(index) & 1) << 7; }
// Two scales per group: d * (1 + 2 * scale) / 8, the low nibble for pairs 0, 1 and the high one for pairs 2, 3.
inline QuantCoef quant_iq2_coef(ushort d, uint scales) {
  const float s = float(as_type<half>(d));
  return {float2(s * float(1 + 2 * (scales & 0xF)) * 0.125f, s * float(1 + 2 * ((scales >> 4) & 0xF)) * 0.125f)};
}
// The 32 signs of a group, element 8l + 4h + 2k + i's at bit 16i + 8k + 4h + l: those of the four elements of a grid word
// lie a byte apart. They are the changes between a word's bits four apart, which leaves bits 0..3 free for the group's
// scale.
inline uint quant_xxs_signs(uint word) { return word ^ rotate(word, 4u); }
// A chunk's two grid indices, its signs from its first element on, and the scale.
struct QuantXXSChunk { uint grid, signs, scale; };
inline QuantXXSChunk quant_xxs_chunk(uint grid, uint word, ushort c) {
  return {grid, quant_xxs_signs(word) >> (4 * (c & 1) + (c >> 1)), word & 0xF};
}
inline bool2 quant_xxs_negated(QuantXXSChunk q, uint p) {
  const uint bit = 8 * (p & 1) + 2 * (p >> 1);
  return bool2(q.signs & (1u << bit), q.signs & (1u << (bit + 16)));
}
// IQ3_XXS: plane0 halfword c the 8-bit grid indices of elements 4c..4c+3 and 16+4c..16+4c+3, then the group's sign
// word; meta half d. value = d * (1 + 2 * scale) / 4 * signed grid value.
struct FmtIQ3XXS {
  QUANT_FORMAT(GGUF_FMT_IQ3XXS, QuantGrid, 0, 32, true);
  struct Payload { packed_uint3 a; }; typedef QuantXXSChunk Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *) { return {*((device packed_uint3 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    return quant_xxs_chunk(((c & 2 ? w.a.y : w.a.x) >> (16 * (c & 1))) & 0xFFFF, w.a.z, c);
  }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) {
    return quant_xxs_chunk(((device ushort *)p0)[c], ((device uint *)p0)[2], c);
  }
  QUANT_GRID(kIQ3XXS)
  static uint2 words(Chunk q) { return uint2(q.grid & 0xFF, q.grid >> 8); }
  static bool2 negated(Chunk q, uint p) { return quant_xxs_negated(q, p); }
  static QuantCoef coef(Meta mt, Chunk q) { return {float2(float(as_type<half>(mt)) * float(1 + 2 * q.scale) * 0.25f)}; }
};
// IQ2_XXS: plane0 halfword h the 8-bit grid indices of elements 8h..8h+7 and 16+8h..16+8h+7, then the group's sign
// word; meta half d. value = d * (1 + 2 * scale) / 8 * signed grid value. Bit 16 of a chunk's `grid` is its half.
struct FmtIQ2XXS {
  QUANT_FORMAT(GGUF_FMT_IQ2XXS, QuantGrid, 0, 32, true);
  struct Payload { uint2 a; }; typedef QuantXXSChunk Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint2 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    return quant_xxs_chunk(((w.a.x >> (16 * (c >> 1))) & 0xFFFF) | uint(c & 1) << 16, w.a.y, c);
  }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  QUANT_GRID(kIQ2XXS)
  static uint2 words(Chunk q) { return 2 * uint2(q.grid & 0xFF, (q.grid >> 8) & 0xFF) + (q.grid >> 16); }
  static bool2 negated(Chunk q, uint p) { return quant_xxs_negated(q, p); }
  static QuantCoef coef(Meta mt, Chunk q) { return {float2(float(as_type<half>(mt)) * float(1 + 2 * q.scale) * 0.125f)}; }
};
// IQ2_XS: plane0 four 16-bit entries, entry l (elements 8l..8l+7) a 9-bit grid index and a 7-bit sign index; plane1 the
// scales of the first (bits 0..3) and last 16 elements; meta half d. value = d * (1 + 2 * scale) / 8 * signed value.
struct FmtIQ2XS {
  QUANT_FORMAT(GGUF_FMT_IQ2XS, QuantGrid, 0, 16, true);
  struct Payload { uint2 a; uchar b; }; typedef uint2 Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint2 *)p0), *p1}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = 16u * (c >> 1), h = 4u * (c & 1), e0 = (w.a.x >> l) & 0xFFFF, e1 = (w.a.y >> l) & 0xFFFF;
    const uint signs = ((quant_signs7(e0 >> 9) >> h) & 0xF) | ((quant_signs7(e1 >> 9) >> h) & 0xF) << 4;
    return uint2((e0 & 511) | (e1 & 511) << 16, signs | uint(w.b) << 8 | uint(c & 1) << 16);
  }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  QUANT_GRID(kIQ2XS)
  static uint2 words(Chunk q) { return 2 * uint2(q.x & 0xFFFF, q.x >> 16) + ((q.y >> 16) & 1); }
  static bool2 negated(Chunk q, uint p) { return quant_byte_signs(q.y, p); }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};
// IQ2_S: plane0 the entries' low index bytes, then their sign bytes; plane1 two high index bits of entry l at bits 2l,
// then a scales byte; meta half d. Chunk and value as IQ2_XS's.
struct FmtIQ2S {
  QUANT_FORMAT(GGUF_FMT_IQ2S, QuantGrid, 0, 16, true);
  struct Payload { uint2 a; ushort b; }; typedef uint2 Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint2 *)p0), *((device ushort *)p1)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, h = 4u * (c & 1), qh = w.b;
    const uint i0 = ((w.a.x >> (8 * l)) & 0xFF) | ((qh >> (2 * l)) & 3) << 8;
    const uint i1 = ((w.a.x >> (8 * l + 16)) & 0xFF) | ((qh >> (2 * l + 4)) & 3) << 8;
    const uint signs = ((w.a.y >> (8 * l + h)) & 0xF) | ((w.a.y >> (8 * l + 16 + h)) & 0xF) << 4;
    return uint2(i0 | i1 << 16, signs | (qh >> 8) << 8 | uint(c & 1) << 16);
  }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  QUANT_GRID(kIQ2S)
  static uint2 words(Chunk q) { return 2 * uint2(q.x & 0xFFFF, q.x >> 16) + ((q.y >> 16) & 1); }
  static bool2 negated(Chunk q, uint p) { return quant_byte_signs(q.y, p); }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};
// Bytes 0, 1 and 2, 3 of a word in pair order.
inline uint2 quant_byte_pairs(uint v) { return uint2((v & 0xFFu) | (v & 0xFF00u) << 8, ((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u)); }
// The codes 8 (grid value + 1) + 1 + delta, delta = +-1, so Zero is 9. q: the grid indices of pairs 0, 1 (bits 0..10)
// and 2, 3 (11..21), which half of their entries (22) and their negative deltas (23, 24).
inline uint4 quant_iq1_codes(uint q) {
  const uint h = 4 * ((q >> 22) & 1);
  const uint2 lo = quant_byte_pairs((kIQ1SGrid[q & 0x7FF] >> h) & 0x0F0F0F0Fu);
  const uint2 hi = quant_byte_pairs((kIQ1SGrid[(q >> 11) & 0x7FF] >> h) & 0x0F0F0F0Fu);
  const uint2 delta = select(uint2(0x00020002u), uint2(0u), bool2((q >> 23) & 1, (q >> 24) & 1));
  return uint4(lo << 3 | delta.x, hi << 3 | delta.y);
}

// IQ1_S: plane0 four low index bytes (entry l: elements 8l..8l+7); plane1 the high index bits of entry l at bits 3l, a
// 3-bit scale at 12, a negative delta at 15; meta half d. value = d * (2 * scale + 1) * (code - 9) / 8.
struct FmtIQ1S {
  QUANT_FORMAT(GGUF_FMT_IQ1S, QuantLinear, 9, 32, true);
  struct Payload { uint a; ushort b; }; typedef uint Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return {*((device uint *)p0), *((device ushort *)p1)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, qh = w.b;
    const uint i0 = ((w.a >> (8 * l)) & 0xFF) | ((qh >> (3 * l)) & 7) << 8;
    const uint i1 = ((w.a >> (8 * l + 16)) & 0xFF) | ((qh >> (3 * l + 6)) & 7) << 8;
    return i0 | i1 << 11 | uint(c & 1) << 22 | ((qh >> 15) & 1) * 3 << 23 | ((qh >> 12) & 7) << 25;
  }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  static uint4 codes(Chunk q) { return quant_iq1_codes(q); }
  static QuantCoef coef(Meta mt, Chunk q) {
    return {float2(float(as_type<half>(mt)) * float(2 * ((q >> 25) & 7) + 1) * 0.125f)};
  }
};
// NVFP4_64: the same in 64-element blocks; meta 4 E4M3 scales, then g.
struct FmtNVFP464 {
  QUANT_FORMAT(GGUF_FMT_NVFP464, QuantCodebook, 0, 16, false);
  struct Payload { uint4 a; }; typedef uint Chunk; struct Meta { uint sc; float g; }; typedef float Scale;
  static half value(uint i) { return half(kFP4Values[i]); }
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint4 *)p0)}; }
  static Meta loadMeta(device uchar *m) { Meta r; r.sc = *((device uint *)m); r.g = *((device float *)(m + 4)); return r; }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) { return *((device uint *)(p0 + 4 * c)); }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const uint pair = mt.sc >> (16u * (j & 1));   // the E4M3 scales of both 16-groups
    return {float2(quant_e4m3_pair(quant_byte_pairs(pair).x)) * (128.0f * mt.g)};
  }
};
template <uint F> struct FmtTwoBit {
  QUANT_FORMAT(F, QuantLinear, 1, 32 * MetaGroups, false);
  struct Payload { uint2 a; }; typedef uint Chunk; typedef ushort Meta;
  static Payload load(device uchar *p0, device uchar *) { return {*((device uint2 *)p0)}; }
  static Meta loadMeta(device uchar *m) { return *((device ushort *)m); }
  static Chunk chunk(Payload w, ushort c) { return quant_spread2(w.a[c >> 1] >> (16 * (c & 1))); }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) { return quant_spread2(*((device ushort *)(p0 + 2 * c))); }
  static uint4 codes(Chunk q) { return (uint4(q) >> uint4(0, 4, 8, 12)) & 0x00030003u; }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};
typedef FmtTwoBit<GGUF_FMT_Q20> FmtQ20;
// The GGUF format whose planes hold Bits-bit codes in the same layout.
template <uint Bits> struct AffinePlanes;
template <> struct AffinePlanes<4> { typedef FmtQ4K F; };
// MLX affine, Bits-bit unsigned codes in groups of 32 * Groups; meta the group's bf16 s and z. value = s * code + z.
template <uint Bits, uint Groups> struct FmtAffine {
  typedef typename AffinePlanes<Bits>::F Planes;
  QUANT_FORMAT(GGUF_FMT_AF4G64, QuantLinear, 0, 32 * MetaGroups, false);
  typedef typename Planes::Payload Payload; typedef typename Planes::Chunk Chunk; typedef uint Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return Planes::load(p0, p1); }
  static Meta loadMeta(device uchar *m) { return *((device uint *)m); }
  static Chunk chunk(Payload w, ushort c) { return Planes::chunk(w, c); }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) { return Planes::loadChunk(p0, p1, c); }
  static uint4 codes(Chunk q) {
    if constexpr (Bits == 8) return uint4(quant_byte_pairs(q.x), quant_byte_pairs(q.y));
    else return Planes::codes(q);
  }
  static QuantCoef coef(Meta mt, ushort) {
    return {float2(float(as_type<bfloat>(ushort(mt & 0xFFFF)))), float2(float(as_type<bfloat>(ushort(mt >> 16))))};
  }
};
template <class F> struct QuantWideCodes { static constexpr constant bool value = false; };
#ifdef BQ_QWEN_TILES
// BF16, F16: plane0 the 16-bit values (bytes 16c..16c+15 = chunk c); meta an fp32 scale g per block. value = g * x.
template <uint F, class V> struct FmtFloat16 {
  QUANT_FORMAT(F, QuantFloat16, 0, 32 * MetaGroups, false);
  typedef V Value;
  struct Payload { uint4 a, b, c, d; }; typedef uint4 Chunk; typedef float Meta;
  static Payload load(device uchar *p0, device uchar *) {
    device const uint4 *w = (device const uint4 *)p0;
    return {w[0], w[1], w[2], w[3]};
  }
  static Meta loadMeta(device uchar *m) { return *((device float *)m); }
  static Chunk chunk(Payload w, ushort c) { return c < 2 ? (c ? w.b : w.a) : (c == 2 ? w.c : w.d); }
  static Chunk loadChunk(device uchar *p0, device uchar *, ushort c) { return *((device uint4 *)(p0 + 16 * c)); }
  static uint4 values(Chunk q) { return q; }
  static QuantCoef coef(Meta g, ushort) { return {float2(g)}; }
};
typedef FmtFloat16<GGUF_FMT_BF16, bfloat> FmtBF16;
#endif

#undef QUANT_FORMAT
#undef QUANT_FORMAT_OWN_SCALES
#undef QUANT_FORMAT_META

using FmtAF4G64 = FmtAffine<4, 2>;
