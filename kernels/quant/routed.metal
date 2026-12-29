// Keep all rows for each expert together. Use 32-slot matrix groups during
// prefill and two-slot vector groups in decode. Zero marks a padded slot.
kernel void route_init(device uint *sizes [[buffer(0)]],constant uint *p [[buffer(15)]],
                       uint lane [[thread_index_in_simdgroup]]){
    if(lane<8)sizes[lane]=(lane%4==0?p[lane/4]:uint(lane%4==2));
}
kernel void route_group(device const uint *route [[buffer(0)]],device uint *groups [[buffer(1)]],
                        device atomic_uint *sizes [[buffer(2)]],constant uint *p [[buffer(15)]],
                        uint expert [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup uint members[BQ_SLOTS];
    const uint slots=p[0],tile=p[1];
    uint count=0;
    for(uint start=0;start<slots;start+=32){
        uint slot=start+lane;
        uint match=uint(slot<slots && route[slot]==expert);
        uint pos=count+simd_prefix_exclusive_sum(match);
        if(match)members[pos]=slot+1;
        count+=simd_sum(match);
    }
    if(!count)return;
    uint offset=0,n=(count+tile-1)/tile;
    if(!lane){
        offset=atomic_fetch_add_explicit(sizes+1,n,memory_order_relaxed);
        atomic_fetch_add_explicit(sizes+5,n,memory_order_relaxed);
    }
    offset=simd_broadcast_first(offset);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<n*tile;i+=32)groups[offset*tile+i]=i<count?members[i]:0;
}

// Each half-SIMD computes two output channels for one or two assignments.
// Sixteen columns per lane amortize unpacking the scales. Keep the same
// reduction tree for both single-token and grouped verification.
template<uint K,uint N>
inline void expert_dot(device const uchar *w,device const Act *x,device float *y,constant uint *p,
                       uint row,uint2 slots,uint lane){
    const uint cols=p[0],rows=p[1],stride=p[2];
    const uint idx=lane%16,pair=idx/4,shift=(pair%2)*16,j=idx%8*8,h=idx/8;
    float sum[N][2]={{0}};
    uint offset[N];
    for(uint i=0;i<N;i++){
        uint slot=slots[i]-1;
        offset[i]=(p[5]?slot:slot/8)*cols/4+(K==14?(h*128+j)/4:pair*16+(idx%4)*2);
    }
    for(uint block=0;block<cols/256;block++){
        float4 a[N][2],b[N][2];
        for(uint i=0;i<N;i++){
            device const Act4 *v=reinterpret_cast<device const Act4 *>(x)+block*64+offset[i];
            for(uint z=0;z<2;z++){a[i][z]=float4(v[z]);b[i][z]=float4(v[(K==14?16:8)+z]);}
        }
        for(uint r=0;r<2;r++){
            uint2 q,hi;float2 lo,up;
            if(K==14){
                // A 210-byte block is only two-byte aligned.
                device const uchar *base=w+block*210+r*stride;
                uint2 low=as_type<uint2>(*reinterpret_cast<device const packed_ushort4 *>(base+h*64+j));
                uint2 high=as_type<uint2>(*reinterpret_cast<device const packed_ushort4 *>(base+128+32*h+j%32))>>(2*(j/32));
                q=(low&0x0f0f0f0f)|((high&0x03030303)<<4);
                hi=((low>>4)&0x0f0f0f0f)|(high&0x30303030);
                device const char *sc=reinterpret_cast<device const char *>(base+192)+8*h+j/16;
                float d=float(*reinterpret_cast<device const half *>(base+208));
                lo.x=d*float(sc[0]);up.x=d*float(sc[4]);lo.y=32.f*lo.x;up.y=32.f*up.x;
            }else{
                device const uint *base=reinterpret_cast<device const uint *>(w+r*stride)+block*(K==13?44:36);
                uint4 meta=*reinterpret_cast<device const uint4 *>(base);
                float2 d=float2(as_type<half2>(meta.x));
                uint scale=meta.y>>shift,bias=meta.z>>shift;
                if(pair>=2){
                    uint extra=meta.w>>shift;
                    scale=((scale>>2)&0x3030)|(extra&0x0f0f);
                    bias=((bias>>2)&0x3030)|((extra>>4)&0x0f0f);
                }
                lo=d*float2(scale&63,bias&63);up=d*float2((scale>>8)&63,(bias>>8)&63);
                uint2 bits=reinterpret_cast<device const uint2 *>(base+(K==13?12:4))[idx];
                q=bits&0x0f0f0f0f;hi=(bits>>4)&0x0f0f0f0f;
                if(K==13){
                    uint2 high=reinterpret_cast<device const uint2 *>(base+4)[idx%4]>>(pair*2);
                    q|=(high&0x01010101)<<4;hi|=(high&0x02020202)<<3;
                }
            }
            for(uint z=0;z<2;z++){
                float4 l=float4(as_type<uchar4>(q[z]))*lo.x-lo.y,c=float4(as_type<uchar4>(hi[z]))*up.x-up.y;
                for(uint i=0;i<N;i++)sum[i][r]+=dot(l,a[i][z])+dot(c,b[i][z]);
            }
        }
    }
    for(uint i=0;i<N;i++)for(uint r=0;r<2;r++){
        float result=sum[i][r];
        for(uint z=8;z;z/=2)result+=simd_shuffle_xor(result,z);
        if(!idx)y[(slots[i]-1)*rows+row+r]=result;
    }
}

#define ROUTED(K) kernel void routed##K(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *y [[buffer(2)]],device const uint *route [[buffer(3)]],device const uint2 *groups [[buffer(4)]], \
    constant uint *p [[buffer(15)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){ \
    const uint row=4*(4*group.x+simd)+2*(lane/16); \
    const uint2 slots=p[6]?groups[group.y]:uint2(group.y+1,0); \
    device const uchar *weight=w+(size_t(route[slots.x-1])*p[1]+row)*p[2]; \
    if(slots.y)expert_dot<K,2>(weight,x,y,p,row,slots,lane); \
    else expert_dot<K,1>(weight,x,y,p,row,slots,lane);}
ROUTED(12)
ROUTED(13)
ROUTED(14)
