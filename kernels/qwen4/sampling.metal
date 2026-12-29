// Target-only categorical sampling. The host supplies the same position-based
// random draw for every sibling at a given depth. Never sample draft logits.
constant uint SAMPLE_BLOCKS = (BQ_VOCAB + 255) / 256;
constant uint SAMPLE_SPAN = (SAMPLE_BLOCKS + 31) / 32;

inline float probability(float x,float maximum,float temperature){
    return precise::exp((x-maximum)/temperature);
}

kernel void sample_mass(device const float *logits [[buffer(0)]],
                        device const uint2 *peaks [[buffer(1)]],
                        device float *masses [[buffer(2)]],ARGS,GRID){
    if(peaks[id.y].x>=BQ_VOCAB)return;
    const float peak=as_type<float>(peaks[id.y].y),temp=as_type<float>(p[0]);
    device const float *x=logits+id.y*BQ_VOCAB+id.x*256;
    float sum=0;
    const uint width=min(256u,BQ_VOCAB-id.x*256);
    for(uint i=lane;i<width;i+=32)sum+=probability(x[i],peak,temp);
    sum=simd_sum(sum);
    if(!lane)masses[id.y*SAMPLE_BLOCKS+id.x]=sum;
}

// Choose a contiguous interval and turn the global cutoff into a local one.
// Near either boundary, ask the host to replay the full FP64 accumulation.
// Every lane sees the same return value.
inline uint sample_interval(float mass,thread float &cutoff,float margin,uint lane){
    float before=simd_prefix_exclusive_sum(mass);
    uint which=simd_min(before+mass>cutoff?lane:32u);
    if(which==32)return 32;
    cutoff-=simd_broadcast(before,which);
    float width=simd_broadcast(mass,which);
    return cutoff>margin && width-cutoff>margin?which:32u;
}

kernel void sample_token(device const float *logits [[buffer(0)]],
                         device const uint2 *peaks [[buffer(1)]],
                         device const float *masses [[buffer(2)]],
                         device uint2 *output [[buffer(3)]],ARGS,GRID){
    const uint row=id.y;
    const uint2 peak=peaks[row];
    // Keep the nonfinite sentinel distinct from an ambiguous draw.
    if(!lane)output[row]=uint2(peak.x>=BQ_VOCAB?peak.x:BQ_VOCAB,peak.y);
    if(peak.x>=BQ_VOCAB)return;
    simdgroup_barrier(mem_flags::mem_device);
    masses+=row*SAMPLE_BLOCKS;
    float local=0;
    for(uint i=0;i<SAMPLE_SPAN;i++){
        uint block=lane*SAMPLE_SPAN+i;
        if(block<SAMPLE_BLOCKS)local+=masses[block];
    }
    const float total=simd_sum(local);
    float cutoff=as_type<float>(p[row+1])*total;
    const float margin=total*1.6e-5f;
    uint span=sample_interval(local,cutoff,margin,lane);
    if(span==32)return;
    uint b=span*SAMPLE_SPAN+lane;
    float mass=lane<SAMPLE_SPAN && b<SAMPLE_BLOCKS?masses[b]:0.f;
    uint pick=sample_interval(mass,cutoff,margin,lane);
    if(pick>=SAMPLE_SPAN || span*SAMPLE_SPAN+pick>=SAMPLE_BLOCKS)return;

    const uint base=(span*SAMPLE_SPAN+pick)*256+lane*8;
    logits+=row*BQ_VOCAB;
    float weights[8],sum=0;
    for(uint i=0;i<8;i++){
        weights[i]=base+i<BQ_VOCAB?probability(logits[base+i],as_type<float>(peak.y),as_type<float>(p[0])):0.f;
        sum+=weights[i];
    }
    uint group=sample_interval(sum,cutoff,margin,lane);
    if(group!=lane)return;
    for(uint i=0;i<8;i++){
        if(cutoff<weights[i]){
            if(cutoff>margin && weights[i]-cutoff>margin)
                output[row]=uint2(base+i,as_type<uint>(logits[base+i]));
            return;
        }
        cutoff-=weights[i];
    }
}
