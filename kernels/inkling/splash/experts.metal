// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/metal/kernels/shared/{moe,moe_gguf}.metal and kernels/common/moe_gguf_expert_tile.h.
// BQEngine changes: specialize resident Inkling experts and bind a single buffer per projection. See README.md and THIRD_PARTY_NOTICES.

// Gate/up rows are adjacent within an expert in this GGUF. The two
// projections share the same quantizer and per-expert scale.
struct InkTile {
  uint expert, rows, first_row;
};

struct MoeGgufSegment {
  device uchar *w0;
  device uchar *w1;
  device uchar *meta;
};
template<class F, uint K>
inline MoeGgufSegment ink_segment(device uchar *w, uint plane1, uint meta, uint row) {
  constexpr uint groups=K/32;
  return {w + row*groups*F::P0, w+plane1+row*groups*F::P1,
          w+meta+row*(groups/F::MetaGroups)*F::MetaBytes};
}

// Keep the selected experts in index order. Four SIMD groups cover the
// 128 experts, scanning (tile count, row count) as one pair.
kernel void ink_expert_groups(device const uint *ids [[buffer(0)]],device InkTile *tiles [[buffer(1)]],
                              device uint *grid [[buffer(2)]],device uint *routes [[buffer(3)]],
                              device uint *reverse [[buffer(4)]],constant uint *p [[buffer(15)]],
                              uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[128], cursors[128];
  threadgroup uint first[128];
  threadgroup uint2 totals[4];
  const uint size=p[0], cap=p[1];
  atomic_store_explicit(&counts[tid],0u,memory_order_relaxed);
  atomic_store_explicit(&cursors[tid],0u,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint i=tid; i<size; i+=128)
    atomic_fetch_add_explicit(&counts[ids[i]],1u,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rows=atomic_load_explicit(&counts[tid],memory_order_relaxed);
  const uint2 own=uint2((rows+cap-1)/cap,rows);
  uint2 prefix=simd_prefix_exclusive_sum(own);
  if (lane==31) totals[sg]=prefix+own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint live=0;
  for(uint i=0;i<4;i++){
    if (i<sg)prefix+=totals[i];
    live+=totals[i].x;
  }
  first[tid]=prefix.y;
  for(uint t=0;t<own.x;t++)
    tiles[prefix.x+t]=InkTile{tid,min(cap,rows-cap*t),prefix.y+cap*t};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint i=tid; i<size; i+=128) {
    uint id=ids[i];
    uint row=first[id]+atomic_fetch_add_explicit(&cursors[id],1u,memory_order_relaxed);
    routes[row]=i;
    reverse[i]=row;
  }
  // Aligned indirect dispatch arguments for gate/up, down and the chained pass.
  if (tid==0) {
    device uint4 *grids=reinterpret_cast<device uint4 *>(grid);
    grids[0]=grids[1]=uint4(36,live,1,0);
    grids[2]=uint4(live*72,1,1,0);
  }
  if (cap==8) for (uint j=tid;j<live*37;j+=128)grid[12+j]=0;
}

// One SIMD group copies a routed input eight BF16 values per lane. Each
// input has eight routes, so the final group always has eight complete rows.
kernel void ink_gather_rows(device const uint4 *input [[buffer(0)]],device const uint *routes [[buffer(1)]],
                            device uint4 *grouped [[buffer(2)]],uint2 pos [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const uint col = pos.x * 32 + tid % 32, row = pos.y * 8 + tid / 32;
  grouped[row * 288 + col] = input[(routes[row] / 8) * 288 + col];
}

kernel void ink_reduce_rows(device const bfloat4 *output [[buffer(0)]],device const uint *reverse [[buffer(1)]],
                            device const float *weights [[buffer(2)]],device float4 *dst [[buffer(3)]],
                            uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint col=pos.x*32+lane;
  float4 result=0;
  for(uint k=0;k<8;k++){
    const uint slot=pos.y*8+k;
    result+=float4(output[reverse[slot]*576+col])*weights[slot];
  }
  dst[pos.y*576+col]=float4(bfloat4(result));
}

// Out of line: inlined, Apple9 summed an element wrongly under shader validation. Parks its sums times `scale`
// in `my`, its stage.
template <class F, ushort R>
__attribute__((noinline)) void moe_gate_up_staged(device bfloat *x, MoeGgufSegment s, float scale, uint K,
                                                  uint origin, threadgroup half *my, threadgroup half2 *table,
                                                  uint simd_lane) {
  const uint steps = K / GGUF_STAGED_STEP;
  auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
  gguf_zero(acc);
  staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, s.w0, s.w1, s.meta, K, origin, my, table,
                                                                 simd_lane, 0, steps, 0, acc);
  gguf_elements(acc, [&](uint row, uint column, float v) {
    reinterpret_cast<threadgroup bfloat *>(my)[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
  });
}

// Specialize one and two active rows. Both column kernels carry the
// accumulator across K groups in the same order as the staged matmul.
template<class F, ushort R, bool Decode, class Output>
inline void ink_gu(device bfloat *input,device const InkTile *tiles,device const uint *routes,
                   device uchar *w,device const float *scales,Output out,constant uint *p,
                   uint col,uint t,uint lane,uint sg,threadgroup half *stage,threadgroup half2 *lut) {
  const InkTile tile=tiles[t];
  const auto weights=ink_segment<F,2304>(w,p[0],p[1],(tile.expert*2+sg)*1152);
  const float scale=scales[tile.expert];
  device bfloat *x=input+(Decode?0:tile.first_row*2304);
  threadgroup bfloat *gate=reinterpret_cast<threadgroup bfloat *>(stage);
  const auto at=[&](uint r){return Decode ? routes[tile.first_row+r]/8 : r;};
  const uint channel=col*32+lane;
  const auto store=[&](uint r,float up,float g){
    out[(tile.first_row+r)*1152+channel]=bfloat(SoftcappedSwiglu<4,25>::value(up,g));
  };
  if(tile.rows==1) {
    float value[1];
    device bfloat *src=x+at(0)*2304;
    column_dot_rows<F,1>([&](uint){return src;},1,2304,weights.w0,weights.w1,weights.meta,channel,0,72,lut,value);
    const bfloat projected=bfloat(value[0]*scale);
    if(!sg)gate[lane]=projected;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg)store(0,float(projected),float(gate[lane]));
    return;
  }
  if(tile.rows==2){
    const uint i=at(0),j=at(1);
    float sums[2];
    column_dot_rows<F,2>([&](uint r){return x+(r?j:i)*2304;},2,2304,
                         weights.w0,weights.w1,weights.meta,channel,0,72,lut,sums);
    if(!sg) for(uint r=0;r<tile.rows;r++)gate[r*32+lane]=bfloat(sums[r]*scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg)for(uint r=0;r<tile.rows;r++)
      store(r,float(bfloat(sums[r]*scale)),float(gate[r*32+lane]));
    return;
  }
  threadgroup half *my=stage+sg*kStagedSimdgroupStage;
  moe_gate_up_staged<F,R>(x,weights,scale,2304,col*32,my,lut,lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(sg) {
    threadgroup bfloat *up=reinterpret_cast<threadgroup bfloat *>(my);
    for(uint r=0;r<tile.rows;r++){
      uint i=at(r)*32+lane;
      store(r,float(up[i]),float(gate[i]));
    }
  }
}

template<class F,ushort R,class Input>
inline void ink_down(Input input,device const InkTile *tiles,device uchar *w,device const float *scales,
                     device bfloat *out,constant uint *p,uint col,uint t,uint lane,uint sg,
                     threadgroup half *stage,threadgroup half2 *lut) {
  const InkTile tile=tiles[t];
  const auto weights=ink_segment<F,1152>(w,p[0],p[1],tile.expert*2304);
  const float scale=scales[tile.expert];
  auto x=input+tile.first_row*1152;
  uint origin=col*64+sg*32;
  out+=tile.first_row*2304+origin;
  quant_pair_table<F>(lut,sg*32+lane,64);
  if(tile.rows==1) {
    float value[1];
    column_dot_rows<F,1>([&](uint){return x;},1,1152,weights.w0,weights.w1,weights.meta,origin+lane,0,36,lut,value);
    out[lane]=bfloat(value[0]*scale);
    return;
  }
  if(tile.rows==2){
    float sums[2];
    column_dot_rows<F,2>([&](uint r){return x+r*1152;},2,1152,weights.w0,
                          weights.w1,weights.meta,origin+lane,0,36,lut,sums);
    for(uint r=0;r<tile.rows;r++)out[r*2304+lane]=bfloat(sums[r]*scale);
    return;
  }
  threadgroup half *my=stage+sg*kStagedSimdgroupStage;
  auto acc=staged_accumulator<R,32,32>(x,1152,my);
  gguf_zero(acc);
  if constexpr (kCoherentInput<Input>) {
    // The following tile's intermediate may still be in flight.
    staged_accumulate<F,R,32,32>(x,weights.w0,weights.w1,weights.meta,1152,origin,my,lut,
                                 lane,0,36,0,acc,dextents<int,1>{int(tile.rows)});
  } else {
    staged_accumulate<F,R,32,32>(x,weights.w0,weights.w1,weights.meta,1152,origin,my,lut,lane,0,36,0,acc);
  }
  gguf_elements(acc,[&](uint r,uint j,float v){
    if (r<tile.rows)out[r*2304+j]=bfloat(v*scale);
  });
}

static_assert(48 * GGUF_STAGED_COLUMNS <= kStagedSimdgroupStage, "gate and up each fit a full tile");
#define INK_GU(F,S) \
kernel void ink_gu_##S(device bfloat *x [[buffer(0)]],device const InkTile *tiles [[buffer(1)]], \
                        device const uint *routes [[buffer(2)]],device uchar *w [[buffer(3)]], \
                        device const float *scale [[buffer(4)]],device bfloat *y [[buffer(5)]], \
                        constant uint *p [[buffer(15)]],uint2 pos [[threadgroup_position_in_grid]], \
                        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) { \
  threadgroup half stage[kStagedStages]; threadgroup half2 lut[1]; \
  const auto run=[&](auto rows){ \
    ink_gu<F,decltype(rows)::value,false>(x,tiles,routes,w,scale,y,p,pos.x,pos.y,lane,sg,stage,lut); \
  }; \
  if(tiles[pos.y].rows<=8)run(integral_constant<ushort,8>{}); \
  else if(tiles[pos.y].rows<=16)run(integral_constant<ushort,16>{}); \
  else if(tiles[pos.y].rows<=32)run(integral_constant<ushort,32>{}); \
  else run(integral_constant<ushort,48>{}); \
}
#define INK_DOWN(F,S) \
kernel void ink_down_##S(device bfloat *x [[buffer(0)]],device const InkTile *tiles [[buffer(1)]], \
                          device uchar *w [[buffer(2)]],device const float *scale [[buffer(3)]], \
                          device bfloat *y [[buffer(4)]],constant uint *p [[buffer(15)]], \
                          uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
                          uint sg [[simdgroup_index_in_threadgroup]]) { \
  threadgroup half stage[kStagedStages]; threadgroup half2 lut[kQuantPairTableEntries]; \
  const auto run=[&](auto rows){ \
    ink_down<F,decltype(rows)::value>(x,tiles,w,scale,y,p,pos.x,pos.y,lane,sg,stage,lut); \
  }; \
  if(tiles[pos.y].rows<=8)run(integral_constant<ushort,8>{}); \
  else if(tiles[pos.y].rows<=16)run(integral_constant<ushort,16>{}); \
  else if(tiles[pos.y].rows<=32)run(integral_constant<ushort,32>{}); \
  else run(integral_constant<ushort,48>{}); \
}
INK_GU(FmtIQ1S,iq1s)
INK_GU(FmtIQ2XXS,iq2xxs)
INK_GU(FmtIQ2XS,iq2xs)
INK_GU(FmtIQ2S,iq2s)
INK_DOWN(FmtQ20,q20)
INK_DOWN(FmtNVFP464,nvfp464)

// Direct m8 chained scheduling. For Inkling both halves have 36 groups.
// The last gate/up arrival also does any down tile that stopped polling.
template<class Gate,class Down>
inline void ink_chain(device bfloat *x,device const InkTile *tiles,device const uint *routes,device uint *grid,
                      device uchar *gu,device const float *gu_scale,device uchar *down,device const float *down_scale,
                      device coherent(device) bfloat *middle,device bfloat *out,constant uint *p,
                      uint i,uint lane,uint sg,threadgroup half *stage,threadgroup half2 *lut,
                      threadgroup uint *arrival,threadgroup uint *marks) {
  const uint tid=sg*32+lane,live=grid[1];
  device atomic_uint *counters=reinterpret_cast<device atomic_uint *>(grid+12);
  const auto project=[&](uint x0,uint y0){
    ink_down<Down,8>(middle,tiles,down,down_scale,out,p+2,x0,y0,lane,sg,stage,lut);
  };
  if(i<36*live){
    const uint y=i/36;
    ink_gu<Gate,8,true>(x,tiles,routes,gu,gu_scale,middle,p,i%36,y,lane,sg,stage,lut);
    device atomic_uint *tile=counters+y*37;
    if(!split_arrive_last(tile,36,tid,arrival))return;
    if(tid<36)marks[tid]=atomic_exchange_explicit(tile+1+tid,1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<36;j++){
      if(marks[j]==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        project(j,y);
      }
    }
    return;
  }
  const uint j=i-36*live,y=j/36,col=j%36;
  device atomic_uint *mark=counters+y*37+1+col;
  if(!tid){
    bool ready=false;
    for(uint poll=0;poll<4096 && !ready;poll++)
      ready=atomic_load_explicit(mark,memory_order_relaxed)==1;
    arrival[0]=ready || atomic_exchange_explicit(mark,2u,memory_order_relaxed)==1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!arrival[0])return;
  atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
  project(col,y);
}

#define INK_CHAIN(G,D,NAME) \
kernel void ink_chain_##NAME(device bfloat *x [[buffer(0)]],device const InkTile *tiles [[buffer(1)]], \
  device const uint *routes [[buffer(2)]],device uint *grid [[buffer(3)]],device uchar *gu [[buffer(4)]], \
  device const float *gu_scale [[buffer(5)]],device uchar *down [[buffer(6)]],device const float *down_scale [[buffer(7)]], \
  device coherent(device) bfloat *middle [[buffer(8)]],device bfloat *out [[buffer(9)]],constant uint *p [[buffer(15)]], \
  uint i [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){ \
  threadgroup half stage[kStagedStages]; threadgroup half2 lut[kQuantPairTableEntries]; \
  threadgroup uint arrival[1],marks[36]; \
  ink_chain<G,D>(x,tiles,routes,grid,gu,gu_scale,down,down_scale,middle,out,p,i,lane,sg,stage,lut,arrival,marks); \
}
#define INK_CHAIN_DOWNS(G,S) INK_CHAIN(G,FmtQ20,S##_q20) INK_CHAIN(G,FmtNVFP464,S##_nvfp464)
INK_CHAIN_DOWNS(FmtIQ1S,iq1s)
INK_CHAIN_DOWNS(FmtIQ2XXS,iq2xxs)
INK_CHAIN_DOWNS(FmtIQ2XS,iq2xs)
INK_CHAIN_DOWNS(FmtIQ2S,iq2s)

// moe_combine_convolution for one lane. Each SIMD group owns a token,
// each thread a channel. Only earlier ancestors can contribute to a row.
// The ring is much larger than the eight writes and three live taps.
kernel void ink_reduce_convolution(device const bfloat *experts [[buffer(0)]],
                                   device const uint *reverse [[buffer(1)]],
                                   device const float *weights [[buffer(2)]],
                                   device const float *taps [[buffer(3)]],
                                   device float *ring [[buffer(4)]], device float *residual [[buffer(5)]],
                                   constant uint *paths [[buffer(14)]], constant uint *p [[buffer(15)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint row [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat combined[8][32];
  const uint pos=p[0], c=group*32+lane;
  float sum=0.f;
#pragma unroll
  for(uint k=0;k<8;k++) {
    const uint slot=row*8+k;
    sum+=weights[slot]*float(experts[reverse[slot]*2304+c]);
  }
  const bfloat own=bfloat(sum);
  combined[row][lane]=own;
  ring[((pos+row)%16)*6656+4352+c]=float(own);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint depth=ink_depth(paths,row);
  const auto back=[&](uint k) -> bfloat {
    if (k<=depth) return combined[ink_ancestor(paths,row,depth-k)][lane];
    if (k>pos+depth) return bfloat(0.f);
    return bfloat(ring[((pos+depth-k)%16)*6656+4352+c]);
  };
  const float y=short_convolution_y(ShortConvolutionTaps<float>(taps,c),float4(0.f),own,
                                    back(1),back(2),back(3),2.23606797749979f);
  const uint i=row*2304+c;
  residual[i]=float(bfloat(residual[i]+y));
}
