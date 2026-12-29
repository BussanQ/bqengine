// Each SIMD group consumes one packed weight row once and accumulates up to
// eight tokens in registers. Keep the same reduction order at all widths: an
// accepted token must not depend on the number of speculative siblings.
template<uint N>
inline void dense_rows(device const uchar *w,device const Act *x,device float *y,
                       constant uint *params,uint2 group,uint lane,uint simd){
    const uint cols=params[0],rows=params[1],stride=params[2],kind=params[3];
    const uint first=group.y*N,r=group.x*4+simd;
    if(r>=rows)return;
    device const uchar *row=w+size_t(r)*stride;
    uint idx[N];float sum[N]={0};
    for(uint t=0;t<N;t++)idx[t]=(params[4]+min(first+t,params[5]-1))*cols;
    if(kind==8){
        uint j=lane%4*8;
        for(uint block=lane/4;block<cols/32;block+=8){
            device const uchar *b=row+block*34;
            const float d=float(*reinterpret_cast<device const half *>(b));
            device const packed_char4 *q=reinterpret_cast<device const packed_char4 *>(b+2+j);
            float4 a=float4(q[0]),c=float4(q[1]);
            for(uint t=0;t<N;t++){
                device const Act4 *v=reinterpret_cast<device const Act4 *>(x+idx[t]+block*32+j);
                sum[t]+=d*(dot(a,float4(v[0]))+dot(c,float4(v[1])));
            }
        }
    }else if(kind==14){
        const uint j=lane%16*4,h=lane/16;
        for(uint block=0;block<cols/256;block++){
            device const uchar *b=row+block*210;
            const uchar4 lo=uchar4(*reinterpret_cast<device const packed_uchar4 *>(b+h*64+j));
            const uchar4 hi=uchar4(*reinterpret_cast<device const packed_uchar4 *>(b+128+32*h+j%32))>>(2*(j/32));
            const float4 a=float4((lo&15)|((hi&3)<<4))-32.f;
            const float4 c=float4((lo>>4)|(hi&48))-32.f;
            device const char *sc=reinterpret_cast<device const char *>(b+192)+8*h+j/16;
            float d=float(*reinterpret_cast<device const half *>(b+208));
            for(uint t=0;t<N;t++){
                device const Act4 *v=reinterpret_cast<device const Act4 *>(x+idx[t]+block*256+h*128+j);
                sum[t]+=d*(float(sc[0])*dot(a,float4(v[0]))+float(sc[4])*dot(c,float4(v[16])));
            }
        }
    }else{
        device const bfloat4 *bf=reinterpret_cast<device const bfloat4 *>(row);
        for(uint i=lane*4;i<cols;i+=128){
            float4 a=float4(bf[i/4]);
            for(uint t=0;t<N;t++)sum[t]+=dot(a,float4(*reinterpret_cast<device const Act4 *>(x+idx[t]+i)));
        }
    }
    for(uint t=0;t<N;t++){
        float value=simd_sum(sum[t]);
        if(!lane && first+t<params[5])y[(first+t)*rows+r]=value;
    }
}
#define DENSE(N) kernel void dense##N(device const uchar *w [[buffer(0)]], device const Act *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant uint *params [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){dense_rows<N>(w,x,y,params,group,lane,simd);}
DENSE(1)
DENSE(2)
DENSE(4)
DENSE(8)
