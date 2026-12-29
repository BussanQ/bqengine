// Q6_K language head. Reorder the existing 6-bit codes and their original
// scale bytes at upload time. A 32-row slab of 256 columns is still exactly
// 32 * 210 bytes. Each group of 128 threads reads one contiguous K stripe.
constant uint HEAD_Q6=106; // internal layout, not a GGML type number
kernel void pack_head(device const uchar *src [[buffer(0)]],device uchar *dst [[buffer(1)]],
                      constant uint *p [[buffer(15)]],uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]){
    uint i=tid/4,part=tid%4;
    src+=size_t(group.x*32+i)*p[0]+group.y*210;
    dst+=size_t(group.x)*32*p[0]+group.y*6720;
    if(part==0)reinterpret_cast<device ushort *>(dst)[i]=*reinterpret_cast<device const ushort *>(src+208);
    for(uint k=0;k<8;k++){
        if(part<2)dst[64+k*64+i*2+part]=src[192+k*2+part];
        uint2 l=as_type<uint2>(reinterpret_cast<device const packed_ushort4 *>(src+k/4*64+(k%2)*32)[part]);
        uint2 h=as_type<uint2>(reinterpret_cast<device const packed_ushort4 *>(src+128+k/4*32)[part]);
        l=(l>>(k%4/2*4))&0x0f0f0f0f;
        h=(h>>(k%4*2))&0x03030303;
        uint hi=h.x|(h.y<<2);
        reinterpret_cast<device uint *>(dst+576)[k*128+tid]=l.x|(l.y<<4);
        reinterpret_cast<device ushort *>(dst+4672)[k*128+tid]=ushort(hi|(hi>>12));
    }
}
inline void head_weights(device const uchar *w,uint block,uint tid,threadgroup float4 *dst){
    device const uchar *b=w+block/8*6720;
    uint k=block%8;
    float d=float(reinterpret_cast<device const half *>(b)[tid/4])
           *float(reinterpret_cast<device const char *>(b+64)[k*64+tid/2]);
    uint lo=reinterpret_cast<device const uint *>(b+576)[k*128+tid];
    uint hi=reinterpret_cast<device const ushort *>(b+4672)[k*128+tid];
    hi=(hi|(hi<<12))&0x0f0f0f0f;
    uint a=(lo&0x0f0f0f0f)|((hi<<4)&0x30303030);
    uint c=((lo>>4)&0x0f0f0f0f)|((hi<<2)&0x30303030);
    dst[0]=(float4(as_type<uchar4>(a))-32.f)*d;
    dst[1]=(float4(as_type<uchar4>(c))-32.f)*d;
}

// IQ4_XS vocabulary panels use the same 136 bytes per 256 weights as
// the GGUF. A 32-row panel begins with its 32 original scale headers.
// Each following stripe has one 32-bit code word per thread.
constant uint HEAD_IQ4=107;
inline void iq4_panel(device const uchar *panel,uint block,uint tid,
                      threadgroup const char2 *pairs,threadgroup float4 *dst){
    panel+=(block/8)*4352;
    uint g=block%8;
    uint2 meta=reinterpret_cast<device const uint2 *>(panel)[tid/4];
    uint scale=((meta.y>>(4*g))&15u)|(((meta.x>>(16+2*g))&3u)<<4);
    float d=float(as_type<half>(ushort(meta.x)))*(float(scale)-32.f);
    uchar4 bytes=reinterpret_cast<device const uchar4 *>(panel+256)[g*128+tid];
    char2 a=pairs[bytes.x],b=pairs[bytes.y],c=pairs[bytes.z],e=pairs[bytes.w];
    dst[0]=float4(a.x,b.x,c.x,e.x)*d;
    dst[1]=float4(a.y,b.y,c.y,e.y)*d;
}
