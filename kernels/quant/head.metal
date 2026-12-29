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
