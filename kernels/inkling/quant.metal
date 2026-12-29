// The IQ1_S bundle mixes different bit widths even within a projection family.
#define INK_DENSE(NAME,K,N) kernel void NAME(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *out [[buffer(2)]],device const uchar *grids [[buffer(13)]],ARGS, \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float tiles[1024+32*N]; \
    matrix_tile<K,N,false>(w,x,out,p,group,tid,simd,tiles,nullptr,grids); }
INK_DENSE(ink_dense8,MIXED_TILE,8)
INK_DENSE(ink_dense32,MIXED_TILE,32)
INK_DENSE(ink_vocab,23,8)

#define INK_EXPERT device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *out [[buffer(2)]],device const uint *ids [[buffer(3)]],device const uint *groups [[buffer(4)]], \
    device const uchar *grids [[buffer(13)]],ARGS,uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]]
#define INK_TILE(K) kernel void ink_tile##K(INK_EXPERT,uint tid [[thread_index_in_threadgroup]]){ \
    threadgroup float tiles[2048]; \
    device const uint *slots=groups+group.y*32; \
    w+=size_t(ids[slots[0]-1])*p[1]*p[2]; \
    if(slots[24])matrix_tile<K,32,true>(w,x,out,p,group,tid,simd,tiles,slots,grids); \
    else if(slots[16])matrix_tile<K,24,true>(w,x,out,p,group,tid,simd,tiles,slots,grids); \
    else if(slots[8])matrix_tile<K,16,true>(w,x,out,p,group,tid,simd,tiles,slots,grids); \
    else matrix_tile<K,8,true>(w,x,out,p,group,tid,simd,tiles,slots,grids); \
}
INK_TILE(16)
INK_TILE(17)
INK_TILE(19)
INK_TILE(22)
INK_TILE(40)
INK_TILE(42)

// Four channels per SIMD. Two assignments to the same expert can share
// every lookup and weight load. Singletons retain the same reduction tree.
template<uint K,uint N>
inline void ink_rows(device const uchar *w,device const Act4 *x,device float *out,
                     device const uchar *grids,uint stride,uint row,uint lane,uint2 slots){
    constexpr bool down=K==40||K==42;
    constexpr uint width=down?1152:2304;
    float acc[N][4]={{0}};
    for(uint col=lane*8;col<width;col+=256){
        float4 left[N],right[N];
        for(uint t=0;t<N;t++){
            uint slot=slots[t]-1;
            uint offset=((down?slot:slot/8)*width+col)/4;
            left[t]=float4(x[offset]);right[t]=float4(x[offset+1]);
        }
        for(uint r=0;r<4;r++){
            Octet q=decode_octet(w+r*stride,col,K,grids);
            for(uint t=0;t<N;t++)acc[t][r]+=dot(q.a,left[t])+dot(q.b,right[t]);
        }
    }
    for(uint t=0;t<N;t++)for(uint r=0;r<4;r++){
        float value=simd_sum(acc[t][r]);
        if(!lane)out[(slots[t]-1)*2304+row+r]=value;
    }
}
#define INK_ROW(K) kernel void ink_row##K(INK_EXPERT,uint lane [[thread_index_in_simdgroup]]){ \
    const uint row=(group.x*4+simd)*4; \
    uint2 slots=p[6]?uint2(groups[group.y*2],groups[group.y*2+1]):uint2(group.y+1,0); \
    w+=(size_t(ids[slots.x-1])*2304+row)*p[2]; \
    if(slots.y)ink_rows<K,2>(w,reinterpret_cast<device const Act4 *>(x),out,grids,p[2],row,lane,slots); \
    else ink_rows<K,1>(w,reinterpret_cast<device const Act4 *>(x),out,grids,p[2],row,lane,slots);}
INK_ROW(16)
INK_ROW(17)
INK_ROW(19)
INK_ROW(22)
INK_ROW(40)
INK_ROW(42)
