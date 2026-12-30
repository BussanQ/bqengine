// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/gguf_repack.metal and model/GgufPreparation.cpp.
// BQEngine changes: fixed GGUF layouts, direct NVFP4 conversion, BF16 to AF4G64 and BQEngine bindings. See README.md and THIRD_PARTY_NOTICES.

// Word w of the little-endian string of 32 slot values of `bits` bits each (1, 2, 4 or 8).
static inline uint gguf_bit_word(thread const uchar *slots, uint bits, uint w) {
  const uint per = 32 / bits;
  uint word = 0;
  for (uint i = 0; i < per; ++i) word |= uint(slots[w * per + i]) << (bits * i);
  return word;
}
static inline void gguf_store_bits(thread const uchar *slots, uint bits, device uchar *dst) {
  for (uint w = 0; w < bits; ++w) ((device uint *)dst)[w] = gguf_bit_word(slots, bits, w);
}
// 4-bit linear codes: word c holds slots 8c..8c+7, pair p at bits 4p (e0) and 16 + 4p (e1).
static inline void gguf_store_pairs(thread const uchar *slots, device uchar *dst) {
  for (uint c = 0; c < 4; ++c) {
    uint word = 0;
    for (uint i = 0; i < 8; ++i) word |= uint(slots[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1));
    ((device uint *)dst)[c] = word;
  }
}
// Four consecutive 4-bit codes, at bits 0, 8, 16 and 24 of x, as a pair word holds them.
static inline uint gguf_nibble_pairs(uint x) {
  return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u);
}
// Pair word c is qs words c and 4 + c; the multiply gathers bit j of qh[4k..4k+3], which goes to slots
// 8 (k % 4) + 4 (k / 4) on.
static inline void gguf_repack_k_words(device const uchar *blk, uint qs_at, bool fifth, uint j, device uchar *out0,
                                       device uchar *out1) {
  device const uint *qs = (device const uint *)(blk + qs_at + (j / 2) * 32);
  uint4 pairs;
  for (uint c = 0; c < 4; ++c)
    pairs[c] = gguf_nibble_pairs((qs[c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) |
               gguf_nibble_pairs((qs[4 + c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) << 8;
  *(device uint4 *)out0 = pairs;
  if (fifth) {
    device const uint *qh = (device const uint *)(blk + 16);
    uint bits = 0;
    for (uint k = 0; k < 8; ++k)
      bits |= ((((qh[k] >> j) & 0x01010101u) * 0x204081u) >> 21 & 0xFu) << (8 * (k % 4) + 4 * (k / 4));
    *(device uint *)out1 = bits;
  }
}
static inline void gguf_copy_k_head(device const uchar *blk, device uchar *meta) {
  device const uint *head = (device const uint *)blk;
  *(device uint4 *)meta = uint4(head[0], head[1], head[2], head[3]);
}
// Bytes that start on a halfword.
static inline uint gguf_word_at(device const uchar *p) {
  return as_type<uint>(ushort2(*(device const packed_ushort2 *)p));
}
static inline uint2 gguf_words_at(device const uchar *p) {
  return as_type<uint2>(ushort4(*(device const packed_ushort4 *)p));
}
// The 7 signs of eight elements and the eighth that makes them even, element 4h + 2k + i's at bit 16i + 8k + 4h.
struct GgufXXSSigns { uint words[128]; };
constexpr GgufXXSSigns gguf_xxs_signs() {
  GgufXXSSigns signs{};
  for (uint i = 0; i < 128; ++i)
    for (uint e = 0; e < 7; ++e)
      if (i >> e & 1) signs.words[i] ^= 1u << (16 * (e % 2) + 8 * (e / 2 % 2) + 4 * (e / 4)) ^ 1u << 28;
  return signs;
}
constant constexpr auto kGgufXXSSigns = gguf_xxs_signs();
// The sign word of an IQ3_XXS or IQ2_XXS group: 7 signs of elements 8l..8l+6 at bit 7l, the scale at bit 28.
// Cycle l starts at the scale's bit l and turns at each negated element.
static inline uint gguf_xxs_word(uint native) {
  const uint4 groups = uint4(native, native >> 7, native >> 14, native >> 21) & 127;
  constant const uint *signs = kGgufXXSSigns.words;
  uint word = (signs[groups.x] | signs[groups.y] << 1 | signs[groups.z] << 2 | signs[groups.w] << 3) & ~0xFu;
  word |= native >> 28;
  word ^= word << 4;
  word ^= word << 8;
  return word ^ word << 16;
}
// The d a block starts with, once, with its group 0.
static inline void gguf_copy_d(device const uchar *blk, uint j, device uchar *meta) {
  if (j == 0) *(device ushort *)meta = *(device const ushort *)blk;
}
// The bytes of x's low half and of y's by turns.
static inline uint gguf_byte_turns(uint x, uint y) {
  return (x & 0xFF) | (y & 0xFF) << 8 | (x & 0xFF00) << 8 | (y & 0xFF00) << 16;
}
// Where group g of row n writes; each plane is [rows / QUANT_TILE_ROWS][units][QUANT_TILE_ROWS].
struct GgufRepackOutput {
  device uchar *out0, *out1, *meta;
};
static inline GgufRepackOutput gguf_repack_output(constant QuantFormat &f, uint G, uint n, uint g,
                                                  device uchar *plane0, device uchar *plane1, device uchar *meta_plane) {
  const uint b = g / f.meta_groups;
  return {plane0 + quant_tile_index(n, g, G) * f.plane0_bytes, plane1 + quant_tile_index(n, g, G) * f.plane1_bytes,
          meta_plane + quant_tile_index(n, b, G / f.meta_groups) * f.meta_bytes};
}
// Reads some formats as words or halfwords: a GGUF's tensors start on 8 bytes, a safetensors file's 16-bit rows on 2
// (storedRepackRows), and block sizes are multiples of the unit read.
static inline void gguf_repack_group(device const uchar *row, uint layout, uint G, uint n, uint g, device uchar *plane0,
                                     device uchar *plane1, device uchar *meta_plane) {
  const uint fmt = layout & (GGUF_FMT_Q4K_UNIFORM - 1);
  constant QuantFormat &f = kQuantFormats[fmt];
  const uint b = g / f.meta_groups, j = g % f.meta_groups;   // native block b holds meta unit b
  device const uchar *blk = row + ulong(b) * (fmt == GGUF_FMT_NVFP464 ? 36 : f.block_bytes);
  const GgufRepackOutput o = gguf_repack_output(f, G, n, g, plane0, plane1, meta_plane);
  device uchar *out0 = o.out0, *out1 = o.out1, *meta = o.meta;

  uchar lo[32], hi[32];
  switch (fmt) {
    case GGUF_FMT_Q4K:
      gguf_repack_k_words(blk, 16, false, j, out0, out1);
      if (j == 0) gguf_copy_k_head(blk, meta);
      break;
    case GGUF_FMT_Q5K:
      gguf_repack_k_words(blk, 48, true, j, out0, out1);
      if (j == 0) gguf_copy_k_head(blk, meta);
      break;
    case GGUF_FMT_IQ4XS: {
      for (uint l = 0; l < 16; ++l) { const uchar q = blk[8 + 16 * j + l]; lo[quant_slot(l)] = q & 15; lo[quant_slot(16 + l)] = q >> 4; }
      gguf_store_bits(lo, 4, out0);
      if (j == 0) for (uint i = 0; i < 8; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q6K: {
      const uint hb = j / 4, quarter = j % 4;
      for (uint e = 0; e < 32; ++e) {
        lo[quant_slot(e)] = (blk[64 * hb + 32 * (quarter & 1) + e] >> (4 * (quarter >> 1))) & 15;
        hi[quant_slot(e)] = (blk[128 + 32 * hb + e] >> (2 * quarter)) & 3;
      }
      gguf_store_pairs(lo, out0);
      gguf_store_bits(hi, 2, out1);
      if (j == 0) { for (uint i = 0; i < 16; ++i) meta[i] = blk[192 + i]; meta[16] = blk[208]; meta[17] = blk[209]; meta[18] = 0; meta[19] = 0; }
      break;
    }
#ifdef BQ_QWEN_TILES
    case GGUF_FMT_BF16: {
      // Element e of group j is value 32 j + e. No scale is stored: g = 1.
      device const ushort *values = (device const ushort *)blk + 32 * j;
      for (uint e = 0; e < 32; ++e) ((device ushort *)out0)[quant_slot(e)] = values[e];
      if (j == 0) *((device float *)meta) = 1.0f;
      break;
    }
#endif
    case GGUF_FMT_Q80: {
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = blk[2 + e];
      gguf_store_bits(lo, 8, out0);
      meta[0] = blk[0]; meta[1] = blk[1];
      break;
    }
    case GGUF_FMT_Q20: {
      // {d, qs}: element e of group j is bits 2 (e % 4) of qs[8 j + e / 4], so qs byte k goes whole to
      // word k / 2 % 2 at bit 16 (k % 2) + 8 (k / 4).
      device const ushort *qs = (device const ushort *)(blk + 2 + 8 * j);
      const uint q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
      *(device uint2 *)out0 = uint2((q0 & 0xFFu) | (q2 & 0xFFu) << 8 | (q0 >> 8) << 16 | (q2 >> 8) << 24,
                                    (q1 & 0xFFu) | (q3 & 0xFFu) << 8 | (q1 >> 8) << 16 | (q3 >> 8) << 24);
      if (j == 0) *(device ushort *)meta = *(device const ushort *)blk;
      break;
    }
    case GGUF_FMT_IQ3XXS: {   // {d, qs[64], signs and scales[32]}: entry t covers elements 4t..4t+3
      const uint2 q = gguf_words_at(blk + 2 + 8 * j);
      *(device packed_uint3 *)out0 = uint3(gguf_byte_turns(q.x, q.y), gguf_byte_turns(q.x >> 16, q.y >> 16),
                                           gguf_xxs_word(gguf_word_at(blk + 66 + 4 * j)));
      gguf_copy_d(blk, j, meta);
      break;
    }
    case GGUF_FMT_IQ2XXS: {   // {d, {qs[4], signs and scale}[8]}: entry l covers elements 8l..8l+7
      const uint2 q = gguf_words_at(blk + 2 + 8 * j);
      *(device uint2 *)out0 = uint2(gguf_byte_turns(q.x, q.x >> 16), gguf_xxs_word(q.y));
      gguf_copy_d(blk, j, meta);
      break;
    }
    case GGUF_FMT_IQ2XS:   // {d, qs[32] (16-bit), scales[8]}
      *(device uint2 *)out0 = gguf_words_at(blk + 2 + 8 * j);
      *out1 = blk[66 + j];
      gguf_copy_d(blk, j, meta);
      break;
    case GGUF_FMT_IQ1S:   // {d, qs[32], qh[8] (16-bit)}
      *(device uint *)out0 = gguf_word_at(blk + 2 + 4 * j);
      *(device ushort *)out1 = *(device const ushort *)(blk + 34 + 2 * j);
      gguf_copy_d(blk, j, meta);
      break;
    case GGUF_FMT_IQ2S:   // {d, qs[32], signs[32], qh[8], scales[8]}: plane0 the group's qs, then its signs
      *(device uint2 *)out0 = uint2(gguf_word_at(blk + 2 + 4 * j), gguf_word_at(blk + 34 + 4 * j));
      *(device ushort *)out1 = ushort(blk[66 + j] | uint(blk[74 + j]) << 8);
      gguf_copy_d(blk, j, meta);
      break;
    case GGUF_FMT_NVFP464: {
      // GGML packs 16 codes as two half-rows. The expert multiplier stays
      // in its separate per-expert array, so the in-block global is one.
      for (uint e=0; e<32; ++e) {
        const uint z=j*32+e;
        lo[quant_slot(e)]=(blk[4+8*(z/16)+z%8]>>(4*((z/8)%2))) & 15;
      }
      gguf_store_bits(lo,4,out0);
      if (!j) {
        for (uint z=0;z<4;z++) meta[z]=blk[z]==127?0:blk[z]&127;
        *reinterpret_cast<device float *>(meta+4)=1.0f;
      }
      break;
    }
  }
}

// One worker per 32 input values. The host validates block, stack and row
// sizes and supplies the byte offset within the shared file mapping.
kernel void ink_planes(device const uchar *raw [[buffer(0)]],device uchar *dst [[buffer(1)]],
                       constant uint *p [[buffer(15)]],uint i [[thread_position_in_grid]]) {
  uint groups=p[0]/32;
  if (i>=groups*p[1]) return;
  uint row=i/groups;
  gguf_repack_group(raw+p[6]+ulong(row)*p[3],p[2],groups,row,i%groups,dst,dst+p[4],dst+p[5]);
}

// Direct AF4G64 preparation from a BF16 safetensors projection. Compute
// the codes with unrounded scale and bias, then round the metadata to BF16.
kernel void ink_affine_planes(device const bfloat *src [[buffer(0)]],device uchar *dst [[buffer(1)]],
                              device atomic_uint *invalid [[buffer(2)]],
                              constant uint *p [[buffer(15)]],uint i [[thread_position_in_grid]]) {
  uint groups=p[0]/64;
  if (i>=groups*p[1]) return;
  src+=64*i;
  // Only the upper bound is clamped to zero in quantizeAffineGroup.
  float lo=float(src[0]),hi=0;
  for (uint j=0;j<64;j++) {
    if ((as_type<ushort>(src[j]) & 0x7f80u) == 0x7f80u) {
      atomic_store_explicit(invalid,1u,memory_order_relaxed);
      return;
    }
    float v=src[j];
    lo=min(lo,v);
    hi=max(hi,v);
  }
  const bool negative=abs(lo)>abs(hi);
  float step=max(precise::divide(hi-lo,15.0f),1e-7f)*(negative?1.0f:-1.0f);
  float edge=negative?lo:hi;
  float q=round(precise::divide(edge,step));
  if (q!=0.0f)step=precise::divide(edge,q);
  else edge=0.0f;
  uint row=i/groups,block=i%groups;
  reinterpret_cast<device bfloat2 *>(dst+p[5])[quant_tile_index(row,block,groups)]=bfloat2(float2(step,edge));
  for (uint j=0;j<2;j++){
    uchar codes[32];
    for(uint k=0;k<32;k++)
      codes[quant_slot(k)]=uchar(clamp(round(precise::divide(float(src[j*32+k])-edge,step)),0.0f,15.0f));
    gguf_store_pairs(codes,dst+16*quant_tile_index(row,2*block+j,2*groups));
  }
}
