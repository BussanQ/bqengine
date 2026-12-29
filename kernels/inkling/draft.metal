// DFlash2 has independent Q/K norms and full-width split-half RoPE. Its
// convention differs from both the target and the Qwen4 draft.
template<typename T>
inline void ink_rope(device const float *x,device const float *w,device T *out,uint pos,uint lane){
    float f=rms(x,128,lane);
    for(uint i=lane;i<64;i+=32){
        float theta=float(pos)*pow(10000.f,-float(i)/64.f);
        float2 v=float2(x[i]*w[i],x[64+i]*w[64+i])*f;
        float2 u=v*cos(theta)+float2(-v.y,v.x)*sin(theta);
        out[i]=T(u.x);out[i+64]=T(u.y);
    }
}
kernel void ink_draft_kv(device const float *k [[buffer(0)]],device const float *v [[buffer(1)]],
                         device const float *kn [[buffer(2)]],device CacheValue *kv [[buffer(3)]],ARGS,PATHS,GRID){
    uint pos=p[0]+depth_of(paths,id.y),src=id.y*1024+id.x*128;
    uint dst=((p[0]+id.y)%BQ_DRAFT_RING)*2048+id.x*128;
    ink_rope(k+src,kn,kv+dst,pos,lane);
    for(uint j=lane;j<128;j+=32)kv[dst+1024+j]=CacheValue(v[src+j]);
}
kernel void ink_draft_q(device const float *q [[buffer(0)]],device const float *qn [[buffer(1)]],
                        device float *out [[buffer(2)]],ARGS,GRID){
    uint base=(id.y*32+id.x)*128;
    ink_rope(q+base,qn,out+base,p[0]+id.y,lane);
}
template<typename T>
inline void ink_taps(device const T *x,device const float *dyn,device const float *coeff,
                     device T *out,uint2 id,uint lane,uint side){
    uint j=id.x*32+lane,i=id.y*IH+j;
    uint index=side*2*IH+j,group=id.y*576+side*288+j/16;
    float result=float(x[i])*(coeff[index]+dyn[group]);
    if(id.y)result+=float(x[i-IH])*(coeff[index+IH]+dyn[group+144]);
    if(side)result+=float(out[i]);
    out[i]=T(result);
}
#define INK_TAPS(NAME,T,SIDE) kernel void NAME(device const T *x [[buffer(0)]],device const float *dyn [[buffer(1)]], \
     device const float *coeff [[buffer(2)]],device T *out [[buffer(3)]],GRID){ink_taps(x,dyn,coeff,out,id,lane,SIDE);}
INK_TAPS(ink_draft_input,Act,0)
INK_TAPS(ink_draft_out,float,1)
kernel void ink_glu(device const float *gate [[buffer(0)]],device const float *up [[buffer(1)]],
                    device Act *y [[buffer(2)]],GRID){
    uint i=id.y*6912+id.x*32+lane;
    y[i]=Act(silu(gate[i])*up[i]);
}
