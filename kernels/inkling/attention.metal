#ifdef BQ_KV_BF16
using InkKV4=bfloat4;
#else
using InkKV4=float4;
#endif
// Slots hold 8 heads of 128 keys followed by 8 heads of values.
kernel void ink_kv(device const float *k [[buffer(0)]],device const float *v [[buffer(1)]],
                   device const float *kc [[buffer(2)]],device const float *vc [[buffer(3)]],
                   device const float *kd [[buffer(4)]],device const float *vd [[buffer(5)]],
                   device float *ring [[buffer(6)]],device CacheValue *kv [[buffer(7)]],ARGS,PATHS,GRID){
    uint j=id.x*128+lane,base=((p[0]+id.y)%p[2])*2048;
    float keys[4],values[4],kk=0,vv=0;
    for(uint r=0;r<4;r++){
        keys[r]=ink_conv(k,kc,kd,ring,paths,p[0],p[1],id.y,j+32*r,1024,0,p[3]!=0);
        values[r]=ink_conv(v,vc,vd,ring,paths,p[0],p[1],id.y,j+32*r,1024,1024,p[3]!=0);
        kk+=keys[r]*keys[r];vv+=values[r]*values[r];
    }
    float clip=rsqrt(max(1.f,simd_sum(kk)/512.f));
    float rmsv=rsqrt(simd_sum(vv)/128.f+1e-6f);
    for(uint r=0;r<4;r++){
        kv[base+j+32*r]=CacheValue(keys[r]*clip);
        kv[base+1024+j+32*r]=CacheValue(values[r]*rmsv);
    }
}
kernel void ink_q(device float *q [[buffer(0)]],device float *r [[buffer(1)]],
                  device const float *qc [[buffer(2)]],device const float *rc [[buffer(3)]],ARGS,PATHS,GRID){
    uint pos=p[0]+depth_of(paths,id.y);
    float tau=p[1]?1.f+.1f*log(max(1.f,float(pos+1)/8192.f)):1.f;
    q+=(id.y*24+id.x)*128;qc+=id.x*128;
    r+=(id.y*24+id.x)*16;rc+=id.x*16;
    float sum=0,x[4];
    for(uint i=0;i<4;i++){
        uint j=i*32+lane;
        x[i]=q[j]*qc[j];sum+=x[i]*x[i];
    }
    float rel=lane<16?r[lane]*rc[lane]:0;
    float qfac=tau*rsqrt(max(1.f,simd_sum(sum)/512.f));
    float rfac=tau*rsqrt(max(1.f,simd_sum(rel*rel)/64.f));
    for(uint i=0;i<4;i++)q[i*32+lane]=x[i]*qfac;
    if(lane<16)r[lane]=rel*rfac;
}

// Four independent online softmax reductions share one output head. Target
// rows apply the learned relative bias and a zero-value attention sink.
// Draft noise rows use all positions in the proposed block and no sink.
template<bool Draft>
inline void ink_attend(device const float4 *q,device const InkKV4 *kv,device const float *rel,
                       device const float *bias,device const float *sinks,device const float4 *gate,
                       device Act4 *y,constant uint *p,constant uint *paths,uint2 id,
                       uint lane,uint simd,threadgroup float4 *partial,threadgroup float2 *stats){
    const uint heads=Draft?32:24,head=id.y*heads+id.x;
    const uint khead=id.x/(Draft?4:3),slot=head*32+lane;
    const uint pos=p[0]+depth_of(paths,id.y);
    const uint end=Draft?p[0]+p[3]:pos+1;
    const uint start=end>p[2]?end-p[2]:0;
    float4 query=q[slot],acc=0;
    float r=(!Draft && lane<16)?rel[head*16+lane]:0;
    float peak=-INFINITY,sum=0;
    // Committed history is linear even with a speculative tree. Each
    // strip stops at a ring seam, the relative-bias boundary or the
    // first branched row. Only tree rows need the ancestor index lookup.
    constexpr uint steps=4;
    uint t=start+simd;
    const uint limit=Draft || !paths[0]?end:p[0];
    while(t<limit){
        uint index=t%p[1];
        const bool relative=!Draft && pos-t<1024;
        uint stop=t+min(limit-t,p[1]-index);
        if (!Draft && !relative) stop=min(stop,pos-1023);
        uint at=index*512+khead*32+lane;
        for(;t+4*(steps-1)<stop;t+=4*steps,at+=4*steps*512) {
            float scores[steps];
            float4 values[steps];
            #pragma unroll
            for(uint i=0;i<steps;i++){
                uint base=at+i*4*512;
                float score=dot(query,float4(kv[base]))*rsqrt(128.f);
                if(relative && lane<16)score+=r*bias[(pos-t-i*4)*16+lane];
                scores[i]=simd_sum(score);
                values[i]=float4(kv[base+256]);
            }
            #pragma unroll
            for(uint i=0;i<steps;i++){
                float next=max(peak,scores[i]),a=exp(peak-next),b=exp(scores[i]-next);
                acc=acc*a+b*values[i];sum=sum*a+b;peak=next;
            }
        }
        for(;t<stop;t+=4,at+=4*512){
            float score=dot(query,float4(kv[at]))*rsqrt(128.f);
            if(relative && lane<16)score+=r*bias[(pos-t)*16+lane];
            score=simd_sum(score);
            float next=max(peak,score),a=exp(peak-next),b=exp(score-next);
            acc=acc*a+b*float4(kv[at+256]);sum=sum*a+b;peak=next;
        }
    }
    for(;t<end;t+=4){
        uint ix=Draft?t:physical(paths,p[0],id.y,t);
        uint at=(ix%p[1])*512+khead*32+lane;
        float score=dot(query,float4(kv[at]))*rsqrt(128.f);
        if(!Draft && pos-t<1024 && lane<16)score+=r*bias[(pos-t)*16+lane];
        score=simd_sum(score);
        float next=max(peak,score),a=exp(peak-next),b=exp(score-next);
        acc=acc*a+b*float4(kv[at+256]);
        sum=sum*a+b;
        peak=next;
    }
    partial[simd*32+lane]=acc;
    if(!lane)stats[simd]=float2(peak,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd)return;
    float sink=Draft?-INFINITY:sinks[head];
    peak=sink;
    for(uint j=0;j<4;j++)peak=max(peak,stats[j].x);
    sum=Draft?0.f:exp(sink-peak);acc=0;
    for(uint j=0;j<4;j++){
        float weight=stats[j].y>0?exp(stats[j].x-peak):0.f;
        sum+=weight*stats[j].y;
        acc+=weight*partial[j*32+lane];
    }
    float4 result=acc/sum;
    if(!Draft)result*=1.f/(1.f+exp(-gate[slot]));
    y[slot]=Act4(result);
}
#define INK_ATTN(NAME,DRAFT) kernel void NAME(device const float4 *q [[buffer(0)]],device const InkKV4 *kv [[buffer(1)]], \
    device const float *rel [[buffer(2)]],device const float *bias [[buffer(3)]],device const float *sinks [[buffer(4)]], \
    device const float4 *gate [[buffer(5)]],device Act4 *y [[buffer(6)]],ARGS,PATHS,GRID,uint simd [[simdgroup_index_in_threadgroup]]){ \
    threadgroup float4 partial[128];threadgroup float2 stats[4]; \
    ink_attend<DRAFT>(q,kv,rel,bias,sinks,gate,y,p,paths,id,lane,simd,partial,stats); }
INK_ATTN(ink_attention,false)
INK_ATTN(ink_noise_attention,true)
