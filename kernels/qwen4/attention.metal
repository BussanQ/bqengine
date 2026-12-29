// Text positions use the same index on all three MRoPE axes. Only cached K/V
// and index keys use the configured storage format; reductions stay in FP32.
#ifdef BQ_KV_BF16
using CacheValue = bfloat;
#else
using CacheValue = float;
#endif
inline float2 rotary(float2 v,uint i,uint pos,uint width){
    float theta=float(pos)*pow(10000000.f,-2.f*float(i)/float(width));
    return v*cos(theta)+float2(-v.y,v.x)*sin(theta);
}
template<typename T>
inline void norm_rope(device const float *x,device const float *w,device T *y,
                      uint d,uint width,uint pos,uint lane){
    float inv=rms(x,d,lane);
    for(uint i=lane;i<width/2;i+=32){
        float2 v=rotary(float2(x[i]*w[i],x[i+width/2]*w[i+width/2])*inv,i,pos,width);
        y[i]=T(v.x);y[i+width/2]=T(v.y);
    }
    for(uint i=width+lane;i<d;i+=32)y[i]=T(x[i]*w[i]*inv);
}

kernel void attention_pack(device const float *qg [[buffer(0)]],device const float *k [[buffer(1)]],
                           device const float *v [[buffer(2)]],device const float *index [[buffer(3)]],
                           device const float *qn [[buffer(4)]],device const float *kn [[buffer(5)]],
                           device float *query [[buffer(6)]],device CacheValue *kv [[buffer(7)]],ARGS,PATHS,GRID){
    uint pos=p[0]+depth_of(paths,id.y),slot=p[0]+id.y;
    if(id.x<16){
        uint h=id.y*16+id.x;
        norm_rope(qg+h*512,qn,query+h*256,256,64,pos,lane);
    }else if(id.x<18){
        uint src=id.y*512+(id.x-16)*256, dest=slot*1152+(id.x-16)*256;
        norm_rope(k+src,kn,kv+dest,256,64,pos,lane);
        for(uint i=lane;i<256;i+=32)kv[dest+512+i]=CacheValue(v[src+i]);
    }else{
        for(uint i=lane;i<128;i+=32)kv[slot*1152+1024+i]=CacheValue(index[id.y*128+i]);
    }
}

// Store the pooled key in its final member, never the first. A rollback into
// this block overwrites the fourth row before pooling again, preserving the
// committed raw prefix. Completed blocks are not repooled on every decode.
kernel void index_pool(device CacheValue *kv [[buffer(0)]],device const float *weight [[buffer(1)]],ARGS,PATHS,GRID){
    uint end=p[0]+depth_of(paths,id.x);
    if(end%4!=3)return;
    uint b=end-3;float values[4],sum=0;
    for(uint j=0;j<4;j++){
        uint i=lane+32*j;float v=0;
        for(uint t=0;t<4;t++)v+=float(kv[physical(paths,p[0],id.x,b+t)*1152+1024+i]);
        values[j]=v*.25f;sum+=values[j]*values[j];
    }
    float inv=rsqrt(simd_sum(sum)/128+1e-6f);
    float2 v=rotary(float2(values[0]*weight[lane],values[1]*weight[lane+32])*inv,lane,b,64);
    device CacheValue *pooled=kv+(p[0]+id.x)*1152+1024;
    pooled[lane]=CacheValue(v.x);pooled[32+lane]=CacheValue(v.y);
    for(uint j=2;j<4;j++)pooled[j*32+lane]=CacheValue(values[j]*inv*weight[j*32+lane]);
}
kernel void index_queries(device const float *q [[buffer(0)]],device const float *weight [[buffer(1)]],
                          device float *out [[buffer(2)]],ARGS,PATHS,GRID){
    uint start=(id.y*4+id.x)*128;
    norm_rope(q+start,weight,out+start,128,64,p[0]+depth_of(paths,id.y),lane);
}
// Apple SIMD matrices assign two consecutive elements to each lane. Verify
// this mapping at initialization before using direct register gathers.
inline uint tile_row(uint lane){return lane/16*4+lane/2%4;}
inline uint tile_col(uint lane){return lane/8%2*4+lane%2*2;}
kernel void check_lanes(device float *layout [[buffer(0)]],uint lane [[thread_index_in_simdgroup]]){
    simdgroup_float8x8 m;
    uint index=tile_row(lane)*8+tile_col(lane);
    m.thread_elements()[0]=float(index);m.thread_elements()[1]=float(index+1);
    simdgroup_store(m,layout,8);
}
inline simdgroup_float8x8 kv_pair(device const CacheValue *p){
#ifdef BQ_KV_BF16
    float2 v=float2(*reinterpret_cast<device const bfloat2 *>(p));
#else
    float2 v=*reinterpret_cast<device const float2 *>(p);
#endif
    simdgroup_float8x8 m;
    m.thread_elements()[0]=v.x;m.thread_elements()[1]=v.y;
    return m;
}

inline uint visible(uint n,uint d){return d==128?min(n,uint(BQ_DRAFT_WINDOW)):(n/4>512?2048+n%4:n);}
// Each workgroup consumes one KV head and all eight query heads sharing it.
// Keep a 128-position tile of scores in threadgroup memory. The draft sees
// only the last 2048 logical positions; the target sees 512 blocks plus tail.
template<uint D>
inline void group_attention(device const float *query,device const CacheValue *kv,device const float *gate,device const uint *selected,
                            device Act *out,device float *partial,constant uint *p,constant uint *paths,uint2 id,uint lane,uint simd,
                            threadgroup uint *keys,threadgroup float *sm){
    const uint local_head=id.y*16;
    id.y+=p[3];
    const uint n=p[0]+depth_of(paths,id.y)+1,tiles=p[2],group=id.x/tiles,tile=id.x%tiles;
    partial+=((local_head+group*8)*17+tile)*(D+2);
    const bool draft=D==128,sparse=!draft && n/4>512;
    const uint count=visible(n,D),start=draft?n-count:0,head=id.y*16+group*8;
    if(tile*128>=count)return;
    const uint valid=min(count-tile*128,128u),tid=simd*32+lane;
    uint pos=tile*128+min(tid,valid-1);
    uint t=start+pos;
    if(sparse)t=pos<2048?selected[id.y*512+pos/4]*4+pos%4:(n/4)*4+pos-2048;
    t=physical(paths,p[0],id.y,t);
    keys[tid]=(draft?(t%BQ_DRAFT_RING)*512:t*1152)+group*D;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i=tile_row(lane),j=tile_col(lane);
    simdgroup_float8x8 score[4];
    uint base[4];
    for(uint l=0;l<4;l++){
        score[l]=simdgroup_float8x8(0.f);
        base[l]=keys[(simd*4+l)*8+i]+j;
    }
    for(uint k=0;k<D;k+=8){
        simdgroup_float8x8 q;
        simdgroup_load(q,query+head*D+k,D,ulong2(0),true);
        for(uint l=0;l<4;l++){
            simdgroup_multiply_accumulate(score[l],kv_pair(kv+base[l]+k),q,score[l]);
        }
    }
    for(uint l=0;l<4;l++)simdgroup_store(score[l],sm+(simd*4+l)*64,8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=simd;h<8;h+=4){
        float v[4],peak=-INFINITY,denom=0;
        for(uint l=0;l<4;l++){
            uint k=lane+l*32;
            v[l]=k<valid?sm[k*8+h]*rsqrt(float(D)):-INFINITY;
            peak=max(peak,v[l]);
        }
        peak=simd_max(peak);
        for(uint l=0;l<4;l++){
            float weight=lane+l*32<valid?exp(v[l]-peak):0.f;
            denom+=weight;sm[(lane+l*32)*8+h]=weight;
        }
        denom=simd_sum(denom);
        if(!lane){
            if(count>128){
                uint dst=h*17*(D+2)+D;
                partial[dst]=peak;partial[dst+1]=denom;
            }else sm[1024+h]=denom;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint R=D/32;
    simdgroup_float8x8 sum[R];
    for(uint r=0;r<R;r++)sum[r]=simdgroup_float8x8(0.f);
    for(uint k=0;k<128;k+=8){
        simdgroup_float8x8 a;
        simdgroup_load(a,sm+k*8,8,ulong2(0),true);
        uint src=keys[k+i]+2*D+j+simd*R*8;
        for(uint r=0;r<R;r++){
            simdgroup_multiply_accumulate(sum[r],a,kv_pair(kv+src+r*8),sum[r]);
        }
    }
    for(uint r=0;r<R;r++){
        uint col=simd*R*8+r*8+j;
        float2 a=float2(sum[r].thread_elements()[0],sum[r].thread_elements()[1]);
        if(count>128)*reinterpret_cast<device float2 *>(partial+i*17*(D+2)+col)=a;
        else{
            if(!draft){
                uint e=(head+i)*2*D+D+col;
                a*=float2(sigmoid(gate[e]),sigmoid(gate[e+1]));
            }
            *reinterpret_cast<device Act2 *>(out+(head+i)*D+col)=Act2(a/sm[1024+i]);
        }
    }
}
#define ATTEND(D) kernel void attend##D(device const float *query [[buffer(0)]],device const CacheValue *kv [[buffer(1)]], \
    device const float *gate [[buffer(2)]],device const uint *selected [[buffer(3)]],device Act *out [[buffer(4)]], \
    device float *partial [[buffer(5)]],ARGS,PATHS,GRID,uint simd [[simdgroup_index_in_threadgroup]]){ \
    threadgroup uint keys[128];threadgroup float sm[1032]; \
    group_attention<D>(query,kv,gate,selected,out,partial,p,paths,id,lane,simd,keys,sm);}
ATTEND(256)
ATTEND(128)
kernel void merge_heads(device const float *partial [[buffer(0)]],device const float *gate [[buffer(1)]],
                        device Act *out [[buffer(2)]],ARGS,PATHS,GRID){
    const uint local_head=id.y*16+id.x;
    id.y+=p[3];
    uint d=p[1],count=visible(p[0]+depth_of(paths,id.y)+1,d);
    if(count<=128)return;
    uint tiles=(count+127)/128,h=id.y*16+id.x;
    device const float *src=partial+local_head*17*(d+2);
    float peak=simd_max(lane<tiles?src[lane*(d+2)+d]:-INFINITY);
    float denom=0,accum[8]={0};
    for(uint t=0;t<tiles;t++){
        float w=exp(src[d]-peak);denom+=w*src[d+1];
        for(uint i=0;i<d/32;i++)accum[i]+=w*src[i*32+lane];
        src+=d+2;
    }
    for(uint i=0;i<d/32;i++){
        uint j=i*32+lane;
        float g=d==128?1.f:sigmoid(gate[2*h*d+d+j]);
        out[h*d+j]=Act(accum[i]*g/denom);
    }
}
