// Stage packed weights and activations once per 32 columns. Four SIMD
// groups own 32 channels and up to 64 prompt rows. Both accumulate in
// the same order, including partial tiles and single-token verification.
template<uint K>
inline void unpack8(device const uchar *row,uint k,uint j,threadgroup float4 *dst){
    if(K==0){
        device const float4 *b=reinterpret_cast<device const float4 *>(row)+k*8+j/4;
        dst[0]=b[0];dst[1]=b[1];
    }else if(K==8){
        device const uchar *b=row+k*34;
        float d=float(*reinterpret_cast<device const half *>(b));
        uint2 q=as_type<uint2>(*reinterpret_cast<device const packed_ushort4 *>(b+2+j));
        dst[0]=float4(as_type<char4>(q.x))*d;dst[1]=float4(as_type<char4>(q.y))*d;
    }else if(K==12 || K==13){
        device const uint *b=reinterpret_cast<device const uint *>(row)+k/8*(K==13?44:36);
        const uint u=k%8,shift=u%4*8;
        uint4 meta=*reinterpret_cast<device const uint4 *>(b);
        float2 d=float2(as_type<half2>(meta.x));
        uint scale=meta.y>>shift,bias=meta.z>>shift;
        if(u>=4){
            uint extra=meta.w>>shift;
            scale=((scale>>2)&48)|(extra&15);
            bias=((bias>>2)&48)|((extra>>4)&15);
        }
        d*=float2(scale&63,bias&63);
        uint2 q=*reinterpret_cast<device const uint2 *>(b+(K==13?12:4)+(u/2)*8+j/4);
        q=(q>>(u%2*4))&0x0f0f0f0f;
        if(K==13){
            uint2 high=*reinterpret_cast<device const uint2 *>(b+4+j/4);
            q|=((high>>u)&0x01010101)<<4;
        }
        dst[0]=float4(as_type<uchar4>(q.x))*d.x-d.y;
        dst[1]=float4(as_type<uchar4>(q.y))*d.x-d.y;
    }else if(K==14){
        device const uchar *b=row+k/8*210;
        uint h=k%8/4,part=k%4;
        uint2 low=as_type<uint2>(*reinterpret_cast<device const packed_ushort4 *>(b+64*h+32*(part%2)+j));
        uint2 high=as_type<uint2>(*reinterpret_cast<device const packed_ushort4 *>(b+128+32*h+j));
        float d=float(*reinterpret_cast<device const half *>(b+208))*float(reinterpret_cast<device const char *>(b)[192+k%8*2+j/16]);
        uint2 bits=((low>>(part/2*4))&0x0f0f0f0f)|(((high>>(part*2))&0x03030303)<<4);
        for(uint i=0;i<2;i++)dst[i]=(float4(as_type<uchar4>(bits[i]))-32.f)*d;
    }else{
        device const bfloat4 *b=reinterpret_cast<device const bfloat4 *>(row)+k*8+j/4;
        dst[0]=float4(b[0]);dst[1]=float4(b[1]);
    }
}

constant uint MIXED_TILE=127;
template<uint K,uint N,bool Routed>
inline void matrix_tile(device const uchar *w,device const Act *x,device float *y,constant uint *p,
                        uint2 group,uint tid,uint simd,threadgroup float *tiles,device const uint *slots,device const uchar *grids){
    constexpr uint A=N>=32?N/16:N/8,B=N>=32?2:1;
    const uint cols=p[0],rows=p[1],r=group.x*32,t=group.y*N;
    const uint i=tid/4,j=tid%4*8;
    const uint a0=N>=32?simd/2*(N/2):0,b0=N>=32?simd%2*16:simd*8;
    uint token;
    if(Routed){
        const uint slot=max(slots[i],1u)-1;
        token=p[5]?slot:slot/8;
    }else token=p[4]+min(t+i,p[5]-1);
    simdgroup_float8x8 accum[A][B];
    for(uint u=0;u<A;u++)for(uint v=0;v<B;v++)accum[u][v]=simdgroup_float8x8(0.f);
    device const uchar *row=w+size_t(min(r+i,rows-1))*p[2];
    for(uint block=0;block<cols/32;block++){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float4 *dst=reinterpret_cast<threadgroup float4 *>(tiles)+tid*2;
        if(K==HEAD_Q6)head_weights(w+size_t(r)*p[2],block,tid,dst);
        else if(K==HEAD_IQ4)
            iq4_panel(w+size_t(r)*p[2],block,tid,reinterpret_cast<threadgroup char2 *>(tiles+1280),dst);
        else if(K==MIXED_TILE) {
            if(p[3]==12)unpack8<12>(row,block,j,dst);
            else if(p[3]==13)unpack8<13>(row,block,j,dst);
            else{
                Octet v=decode_octet(row,block*32+j,p[3],grids);
                dst[0]=v.a;dst[1]=v.b;
            }
        }else if(K==16 || K==17 || K==19 || K==22 || K==23 || K==40 || K==42){
            Octet v=decode_octet(row,block*32+j,K,grids);
            dst[0]=v.a;dst[1]=v.b;
        }else unpack8<K>(row,block,j,dst);
        if(i<N){
            device const Act4 *src=reinterpret_cast<device const Act4 *>(x+token*cols+block*32+j);
            threadgroup Act4 *in=reinterpret_cast<threadgroup Act4 *>(tiles+1024)+tid*2;
            in[0]=src[0];in[1]=src[1];
            if(N==64){
                uint other=p[4]+min(t+32+i,p[5]-1);
                src=reinterpret_cast<device const Act4 *>(x+other*cols+block*32+j);
                in[256]=src[0];in[257]=src[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k+=8){
            ActTile a[A];simdgroup_float8x8 b[B];
            for(uint u=0;u<A;u++)simdgroup_load(a[u],reinterpret_cast<threadgroup Act *>(tiles+1024)+(a0+u*8)*32+k,32);
            for(uint v=0;v<B;v++)simdgroup_load(b[v],tiles+(b0+v*8)*32+k,32,ulong2(0),true);
            for(uint u=0;u<A;u++)for(uint v=0;v<B;v++){
                simdgroup_multiply_accumulate(accum[u][v],a[u],b[v],accum[u][v]);
            }
        }
    }
    if(!Routed && t+N<=p[5] && r+32<=rows){
        for(uint u=0;u<A;u++)for(uint v=0;v<B;v++){
            simdgroup_store(accum[u][v],y+(t+a0+u*8)*rows+r+b0+v*8,rows);
        }
    }else{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint u=0;u<A;u++)for(uint v=0;v<B;v++){
            simdgroup_store(accum[u][v],tiles+(a0+u*8)*32+b0+v*8,32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint l=tid;l<N*32;l+=128){
            if(Routed){
                uint slot=slots[l/32];
                if(slot)y[(slot-1)*rows+r+l%32]=tiles[l];
            }else if(t+l/32<p[5] && r+l%32<rows)y[(t+l/32)*rows+r+l%32]=tiles[l];
        }
    }
}
#define MATRIX(K,N,NAME) kernel void NAME(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant uint *p [[buffer(15)]],uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]]){ \
    threadgroup float tiles[1024+N*32];matrix_tile<K,N,false>(w,x,y,p,group,tid,simd,tiles,nullptr,nullptr);}
MATRIX(0,32,prefill0)
MATRIX(8,32,prefill8)
MATRIX(8,64,prefill8_wide)
MATRIX(30,32,prefill30)
MATRIX(0,8,verify0)
MATRIX(8,8,verify8)
MATRIX(14,8,verify14)
MATRIX(HEAD_Q6,8,verify_head)
MATRIX(30,8,verify30)

// One workgroup owns 32 output channels of a single expert. The group
// metadata routes reads and writes, so no full activation gather is needed.
#define EXPERT(K) kernel void expert##K(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *y [[buffer(2)]],device const uint *ids [[buffer(3)]],device const uint *groups [[buffer(4)]], \
    constant uint *p [[buffer(15)]],uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]]){ \
    threadgroup float tiles[2048]; \
    device const uint *slots=groups+group.y*32; \
    device const uchar *weight=w+size_t(ids[slots[0]-1])*p[1]*p[2]; \
    if(slots[24])matrix_tile<K,32,true>(weight,x,y,p,group,tid,simd,tiles,slots,nullptr); \
    else if(slots[16])matrix_tile<K,24,true>(weight,x,y,p,group,tid,simd,tiles,slots,nullptr); \
    else if(slots[8])matrix_tile<K,16,true>(weight,x,y,p,group,tid,simd,tiles,slots,nullptr); \
    else matrix_tile<K,8,true>(weight,x,y,p,group,tid,simd,tiles,slots,nullptr);}
EXPERT(12)
EXPERT(13)
EXPERT(14)
