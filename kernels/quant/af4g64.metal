// SPDX-License-Identifier: Apache-2.0
// Shared preparation for both Metal paths. Included after the GGUF helpers.
#ifndef BQ_REPACK_PARAMS
#define BQ_REPACK_PARAMS 15
#endif
// Direct AF4G64 preparation from a BF16 safetensors projection. Compute
// the codes with unrounded scale and bias, then round the metadata to BF16.
kernel void ink_affine_planes(device const bfloat *src [[buffer(0)]],device uchar *dst [[buffer(1)]],
                              device atomic_uint *invalid [[buffer(2)]],
                              constant uint *p [[buffer(BQ_REPACK_PARAMS)]],uint i [[thread_position_in_grid]]) {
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
