// DFlash2 BF16. The same ring stores the injected target features and the
// tentative noise rows. Positions ahead of the accepted cursor are invisible.
kernel void draft_kv(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                     device const float *kn [[buffer(2)]], device CacheValue *kv [[buffer(3)]],ARGS,PATHS,GRID){
    uint pos=p[0]+depth_of(paths,id.y), src=id.y*256+id.x*128, dst=((p[0]+id.y)%BQ_DRAFT_RING)*512+id.x*128;
    norm_rope(k+src,kn,kv+dst,128,128,pos,lane);
    for(uint i=lane;i<128;i+=32)kv[dst+256+i]=CacheValue(v[src+i]);
}
kernel void draft_q(device const float *q [[buffer(0)]], device const float *qn [[buffer(1)]],
                    device float *query [[buffer(2)]],ARGS,GRID){
    uint base=(id.y*16+id.x)*128;
    norm_rope(q+base,qn,query+base,128,128,p[0]+id.y,lane);
}

// Two dynamic taps per 16 channels. Left padding restarts at the anchor,
// independently for the input and output sides of each sublayer.
template<typename T>
inline void draft_taps(device const T *x,device const float *dynamic,device const float *base,
                       device T *out,constant uint *p,uint2 id,uint lane){
    uint j=id.x*32+lane,i=id.y*2048+j,b=p[0]*4096+j,c=id.y*512+p[0]*256+j/16;
    float v=float(x[i])*(base[b]+dynamic[c]);
    if(id.y)v+=float(x[i-2048])*(base[b+2048]+dynamic[c+128]);
    if(p[0])v+=float(out[i]);
    out[i]=T(v);
}
#define DRAFT_TAPS(NAME,T) kernel void NAME(device const T *x [[buffer(0)]],device const float *dynamic [[buffer(1)]], \
    device const float *base [[buffer(2)]],device T *out [[buffer(3)]],ARGS,GRID){draft_taps(x,dynamic,base,out,p,id,lane);}
DRAFT_TAPS(draft_conv,Act)
DRAFT_TAPS(draft_residual,float)

// Reduce raw logits or (ID, logit) pairs. Each group keeps 1 (target) or
// 16 (selector) entries, with the lower token ID winning ties. Non-finite
// inputs propagate an invalid ID to the host instead of becoming proposals.
kernel void rank_logits(device const uint *input [[buffer(0)]], device uint2 *output [[buffer(1)]], ARGS,GRID){
    uint count=p[0], keep=p[1], groups=p[2];
    float score[8]; uint token[8];
    for(uint j=0;j<8;j++){
        uint i=id.x*256+lane+j*32, src=id.y*count+i;
        score[j]=-INFINITY;token[j]=0xffffffffu;
        if(i<count){
            uint bits=input[p[3]?2*src+1:src];
            token[j]=p[3]?input[2*src]:i;
            if((bits&0x7f800000u)==0x7f800000u){token[j]=0xffffffffu;score[j]=INFINITY;}
            else score[j]=as_type<float>(bits);
        }
    }
    for(uint r=0;r<keep;r++){
        float v=-INFINITY;uint idx=0xffffffffu, at=0;
        for(uint j=0;j<8;j++){
            if(score[j]>v || (score[j]==v && token[j]<idx)){v=score[j];idx=token[j];at=j;}
        }
        float peak=simd_max(v);
        uint choice=simd_min(v==peak?idx:0xffffffffu);
        if(idx==choice && v==peak)score[at]=-INFINITY;
        if(!lane)output[(id.y*groups+id.x)*keep+r]=uint2(choice,as_type<uint>(peak));
    }
}

inline float from_bf16(ushort x){return as_type<float>(uint(x)<<16);}
// Every transition in the 16x16 lattice is independent. Only the small
// lattice and token IDs need to cross the GPU/host boundary.
kernel void transition(device const uint2 *ranked [[buffer(0)]],device const float *gate [[buffer(1)]],
                       device const ushort *pred [[buffer(2)]],device const ushort *succ [[buffer(3)]],
                       device float *scores [[buffer(4)]],ARGS,GRID){
    uint2 candidate=ranked[id.y*16+id.x%16];
    uint prev=id.y?ranked[(id.y-1)*16+id.x/16].x:p[0];
    float dotp=0;
    if(prev<p[1] && candidate.x<p[1]){
        for(uint j=lane;j<256;j+=32){
            dotp+=from_bf16(pred[prev*256+j])*gate[id.y*256+j]*from_bf16(succ[candidate.x*256+j]);
        }
    }
    dotp=simd_sum(dotp);
    if(!lane){
        float score=as_type<float>(candidate.y)+dotp;
        if(p[2])score=float(p[2])*tanh(score/float(p[2]));
        scores[id.y*256+id.x]=score;
    }
}
