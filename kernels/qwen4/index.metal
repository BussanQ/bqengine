// Two 8-key blocks per SIMD group. Prompt rows share the same physical
// prefix. In a verification tree, each row must follow its own ancestors.
template<uint T>
inline void score_blocks(device const float *q,device const CacheValue *kv,device float *scores,
                         constant uint *p,constant uint *paths,uint2 id,uint lane,uint simd){
    const uint blocks=p[0],start=p[1],n=p[2];
    const uint i=tile_row(lane),j=tile_col(lane);
    const uint first=(id.x*4+simd)*16,token=p[3]+id.y*T;
    if(first>=blocks || token>=n)return;
    constexpr uint R=T==1?1:T/2;
    simdgroup_float8x8 acc[2][R];uint key[2];
    for(uint l=0;l<2;l++){
        for(uint r=0;r<R;r++)acc[l][r]=simdgroup_float8x8(0.f);
        uint pos=min(first+8*l+i,blocks-1)*4+3;
        if(T==1)pos=pos<=start+depth_of(paths,token)?physical(paths,start,token,pos):0;
        key[l]=pos*1152+1024+j;
    }
    for(uint h=0;h<128;h+=8){
        simdgroup_float8x8 a[2],b[R];
        for(uint l=0;l<2;l++)a[l]=kv_pair(kv+key[l]+h);
        for(uint r=0;r<R;r++){
            if(T==1){
                b[r].thread_elements()[0]=q[token*512+(j%4)*128+h+i];
                b[r].thread_elements()[1]=q[token*512+(j%4+1)*128+h+i];
            }else simdgroup_load(b[r],q+(token+r*2)*512+h,128,ulong2(0),true);
        }
        for(uint l=0;l<2;l++)for(uint r=0;r<R;r++)simdgroup_multiply_accumulate(acc[l][r],a[l],b[r],acc[l][r]);
    }
    for(uint l=0;l<2;l++)for(uint r=0;r<R;r++){
        // Two lanes hold the four index heads of one query and key.
        float sum=max(0.f,acc[l][r].thread_elements()[0])+max(0.f,acc[l][r].thread_elements()[1]);
        sum+=simd_shuffle_xor(sum,1);
        uint row=token+r*2+j/4,b=first+8*l+i;
        if(j%4==0 && (T!=1 || j<4) && row<n && b<(start+depth_of(paths,row)+1)/4){
            scores[(row-p[3])*blocks+b]=sum>0.f?sum:0.f;
        }
    }
}
#define SCORE(T) kernel void index_scores##T(device const float *q [[buffer(0)]],device const CacheValue *kv [[buffer(1)]], \
    device float *scores [[buffer(2)]],ARGS,PATHS,GRID,uint simd [[simdgroup_index_in_threadgroup]]){ \
    score_blocks<T>(q,kv,scores,p,paths,id,lane,simd);}
SCORE(1)
SCORE(8)

// Non-negative scores have the same order as their IEEE-754 bit patterns.
// Refine the 512th largest score five bits at a time. Per-SIMD histograms
// keep scratch space constant even for a 128 Ki token context.
kernel void index_select(device const uint *scores [[buffer(0)]],device uint *selected [[buffer(1)]],
                         ARGS,PATHS,GRID,uint group [[simdgroup_index_in_threadgroup]]){
    const uint row=p[2]+id.y,count=(p[0]+depth_of(paths,row)+1)/4;
    if(count<=512)return;
    constexpr uint G=16;
    threadgroup atomic_uint bins[32*G];threadgroup uint2 totals[G];
    device const uint *s=scores+id.y*p[1];
    uint mask=0,cutoff=0,k=512;
    for(int bit=30;bit>=0;bit-=5){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup atomic_uint *hist=bins+group*32;
        atomic_store_explicit(hist+lane,0u,memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane+group*32;i<count;i+=G*32){
            uint v=s[i];
            if((v&mask)==cutoff)atomic_fetch_add_explicit(hist+((v>>bit)&31),1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint freq=0;
        for(uint g=0;g<G;g++)freq+=atomic_load_explicit(bins+g*32+31-lane,memory_order_relaxed);
        uint prefix=simd_prefix_exclusive_sum(freq);
        uint idx=simd_max(k>prefix && k<=prefix+freq?lane:0u);
        cutoff|=(31-idx)<<bit;k-=simd_broadcast(prefix,idx);mask|=31u<<bit;
    }
    // Scatter contiguous spans in chronological order. Ties go to the
    // oldest keys, regardless of the order the SIMD groups finish in.
    uint span=(count+G-1)/G,begin=group*span,end=min(begin+span,count);
    uint greater=0,equal=0;
    for(uint i=begin+lane;i<end;i+=32){greater+=uint(s[i]>cutoff);equal+=uint(s[i]==cutoff);}
    uint2 own=uint2(simd_sum(greater),simd_sum(equal));
    if(!lane)totals[group]=own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 pair=lane<G?totals[lane]:uint2(0);
    uint ties=512-simd_sum(pair.x),seen=simd_broadcast(simd_prefix_exclusive_sum(pair.y),group);
    uint done=simd_broadcast(simd_prefix_exclusive_sum(pair.x),group)+min(ties,seen);
    for(uint j=begin;j<end;j+=32){
        uint i=j+lane,score=i<end?s[i]:0;
        uint eq=uint(i<end && score==cutoff);
        uint tie_rank=seen+simd_prefix_exclusive_sum(eq);
        uint take=uint(i<end && (score>cutoff || (eq && tie_rank<ties)));
        uint dst=done+simd_prefix_exclusive_sum(take);
        if(take && dst<512)selected[row*512+dst]=i;
        seen+=simd_sum(eq);done+=simd_sum(take);
    }
}
