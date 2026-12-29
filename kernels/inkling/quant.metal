// The IQ1_S bundle mixes different bit widths even within a projection family.
#define INK_DENSE(NAME,K,N) kernel void NAME(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *out [[buffer(2)]],device const uchar *grids [[buffer(13)]],ARGS, \
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float tiles[1024+32*N]; \
    matrix_tile<K,N,false>(w,x,out,p,group,tid,simd,tiles,nullptr,grids); }
INK_DENSE(ink_dense8,MIXED_TILE,8)
INK_DENSE(ink_dense32,MIXED_TILE,32)

// Reorder nibbles once so the target and the draft can read the same head
// in coalesced stripes. Each byte holds channels j and j+4 of one octet.
kernel void ink_pack_vocab(device const uchar *src [[buffer(0)]],device uchar *dst [[buffer(1)]],
                           ARGS,uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]){
    const uint i=tid/4,j=tid%4;
    src+=(group.x*32+i)*p[0]+group.y*136;
    dst+=group.x*32*p[0]+group.y*4352;
    if(!j)reinterpret_cast<device uint2 *>(dst)[i]=*reinterpret_cast<device const uint2 *>(src);
    for(uint g=0;g<8;g++){
        uint2 q=*reinterpret_cast<device const uint2 *>(src+8+g*16+(j%2)*8);
        q=(q>>(j/2*4))&0x0f0f0f0fu;
        reinterpret_cast<device uint *>(dst+256)[g*128+tid]=q.x|(q.y<<4);
    }
}
kernel void ink_vocab(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]],
                      device float *out [[buffer(2)]],ARGS,uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    // The first barrier of matrix_tile publishes the 256-entry codebook.
    threadgroup float tiles[1280+128];
    threadgroup char2 *pairs=reinterpret_cast<threadgroup char2 *>(tiles+1280);
    pairs[tid]=char2(IQ4_CODE[tid%16],IQ4_CODE[tid/16]);
    pairs[tid+128]=char2(IQ4_CODE[tid%16],IQ4_CODE[8+tid/16]);
    matrix_tile<HEAD_IQ4,8,false>(w,x,out,p,group,tid,simd,tiles,nullptr,nullptr);
}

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

// Four channels per SIMD. Up to four assignments to the same expert can share
// every lookup and weight load. Singletons retain the same reduction tree.
template<uint K,uint N>
inline void ink_rows(device const uchar *w,device const Act4 *x,device float *out,
                     device const uchar *grids,uint stride,uint row,uint lane,uint4 slots){
    constexpr bool down=K==40||K==42;
    constexpr uint width=down?1152:2304;
    // Restrict the live accumulators for three/four assignments so
    // the compiler keeps the same dot product order as the single row.
    constexpr uint channels=N>=3?2:4;
    #pragma clang loop unroll(disable)
    for (uint part=0;part<4;part+=channels){
        float acc[N][channels]={{0}};
        for(uint col=lane*8;col<width;col+=256){
            float4 left[N],right[N];
            for(uint t=0;t<N;t++){
                uint slot=slots[t]-1;
                uint offset=((down?slot:slot/8)*width+col)/4;
                left[t]=float4(x[offset]);right[t]=float4(x[offset+1]);
            }
            for(uint r=0;r<channels;r++){
                Octet q=decode_octet(w+(part+r)*stride,col,K,grids);
                for(uint t=0;t<N;t++)acc[t][r]+=dot(q.a,left[t])+dot(q.b,right[t]);
            }
        }
        for(uint t=0;t<N;t++)for(uint r=0;r<channels;r++){
            float value=simd_sum(acc[t][r]);
            if(!lane)out[(slots[t]-1)*2304+row+part+r]=value;
        }
    }
}
#define INK_ROW(K) kernel void ink_row##K(INK_EXPERT,uint lane [[thread_index_in_simdgroup]]){ \
    const uint row=(group.x*4+simd)*4; \
    uint4 slots=p[6]?reinterpret_cast<device const uint4 *>(groups)[group.y]:uint4(group.y+1,0,0,0); \
    w+=(size_t(ids[slots.x-1])*2304+row)*p[2]; \
    if(slots.w)ink_rows<K,4>(w,reinterpret_cast<device const Act4 *>(x),out,grids,p[2],row,lane,slots); \
    else if(slots.z)ink_rows<K,3>(w,reinterpret_cast<device const Act4 *>(x),out,grids,p[2],row,lane,slots); \
    else if(slots.y)ink_rows<K,2>(w,reinterpret_cast<device const Act4 *>(x),out,grids,p[2],row,lane,slots); \
    else ink_rows<K,1>(w,reinterpret_cast<device const Act4 *>(x),out,grids,p[2],row,lane,slots);}
INK_ROW(16)
INK_ROW(17)
INK_ROW(19)
INK_ROW(22)
INK_ROW(40)
INK_ROW(42)

// Tall BF16 projections in the draft occupy few 32-row threadgroups.
// One SIMD owns eight output channels. Feed both fragments from device
// memory, walking K in the same order as the prefill matrix tiles.
kernel void ink_bf8(device const bfloat *w [[buffer(0)]],device const Act *x [[buffer(1)]],
                    device float *out [[buffer(2)]],ARGS,GRID,
                    uint simd [[simdgroup_index_in_threadgroup]]){
    const uint cols=p[0],rows=p[1],first=(id.x*4+simd)*8;
    w+=first*cols;
    x+=p[4]*cols;
    simdgroup_float8x8 sum(0.f);
    for(uint k=0;k<cols;k+=32){
        ActTile inputs[4];
        for(uint i=0;i<4;i++)simdgroup_load(inputs[i],x+k+i*8,cols,ulong2(0),true);
        for(uint i=0;i<4;i++){
            simdgroup_bfloat8x8 weights;
            simdgroup_load(weights,w+k+i*8,cols);
            simdgroup_multiply_accumulate(sum,weights,inputs[i],sum);
        }
    }
    uint channel=first+tile_row(lane),t=tile_col(lane);
    if(t<p[5])out[t*rows+channel]=sum.thread_elements()[0];
    if(t+1<p[5])out[(t+1)*rows+channel]=sum.thread_elements()[1];
}

// All five projections have the same input width and independent outputs.
// A single grid keeps narrow 1024-channel K and V stages out of the tail.
kernel void ink_qkvg(device const uchar *q [[buffer(0)]],device const uchar *k [[buffer(1)]],
                     device const uchar *v [[buffer(2)]],device const uchar *gate [[buffer(3)]],
                     device const Act *qx [[buffer(4)]],device const Act *kx [[buffer(5)]],
                     device const Act *vx [[buffer(6)]],device float *qy [[buffer(7)]],
                     device float *ky [[buffer(8)]],device float *vy [[buffer(9)]],
                     device float *gy [[buffer(10)]],device const uchar *sink [[buffer(11)]],
                     device float *sink_out [[buffer(12)]],device const uchar *grids [[buffer(13)]],
                     ARGS, uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    threadgroup float tiles[1280];
    // Schedule the 24-channel attention sink with the wide projections.
    if(group.x==0){
        matrix_tile<30,8,false>(sink,qx,sink_out,p+24,group,tid,simd,tiles,nullptr,nullptr);
        return;
    }
    group.x--;
    device const uchar *weights=q;
    device const Act *input=qx;
    device float *output=qy;
    uint part=0;
    if(group.x>=160){
        group.x-=160;part=3;weights=gate;output=gy;
    }else if(group.x>=128){
        group.x-=128;part=2;weights=v;input=vx;output=vy;
    }else if(group.x>=96){
        group.x-=96;part=1;weights=k;input=kx;output=ky;
    }
    constant uint *shape=p+6*part;
    if(shape[3]==8)
        matrix_tile<8,8,false>(weights,input,output,shape,group,tid,simd,tiles,nullptr,nullptr);
    else if(shape[3]==14)
        matrix_tile<HEAD_Q6,8,false>(weights,input,output,shape,group,tid,simd,tiles,nullptr,nullptr);
    else matrix_tile<MIXED_TILE,8,false>(weights,input,output,shape,group,tid,simd,tiles,nullptr,grids);
}
