// Inkling 2 Mini, 2304 hidden channels. Slots 0..4 store the normalized
// block stream, slots 5 and 6 the messages from the preceding core pass.
constant uint IH=2304, IC=6656, IR=16;

// Pipeline the loads of a single 2304-channel row without changing the lane reduction.
inline float ink_rms(device const float *x,uint lane){
    float sum=0;
    #pragma unroll 12
    for(uint i=0;i<IH/32;i++){
        float v=x[i*32+lane];
        sum+=v*v;
    }
    return rsqrt(simd_sum(sum)/float(IH)+1e-6f);
}
kernel void ink_embed(device float *x [[buffer(0)]],device const float *w [[buffer(1)]],GRID){
    x+=id.y*IH;
    float inv=ink_rms(x,lane);
    for(uint j=lane;j<IH;j+=32)x[j]=x[j]*inv*w[j];
}
kernel void ink_norm(device const float *x [[buffer(0)]],device const float *w [[buffer(1)]],
                     device Act *out [[buffer(2)]],GRID){
    x+=id.y*IH;out+=id.y*IH;
    float inv=ink_rms(x,lane);
    for(uint j=lane;j<IH/4;j+=32){
        float4 val=reinterpret_cast<device const float4 *>(x)[j];
        float4 scale=reinterpret_cast<device const float4 *>(w)[j];
        reinterpret_cast<device Act4 *>(out)[j]=Act4(val*inv*scale);
    }
}
kernel void ink_store(device const float *x [[buffer(0)]],device float *bank [[buffer(1)]],ARGS,GRID){
    x+=id.y*IH; bank+=(p[0]*p[1]+id.y)*IH;
    float inv=ink_rms(x,lane);
    for(uint j=lane;j<IH/4;j+=32)
        reinterpret_cast<device float4 *>(bank)[j]=reinterpret_cast<device const float4 *>(x)[j]*inv;
}
kernel void ink_prelude(device const float *x [[buffer(0)]],device float *saved [[buffer(1)]],GRID){
    uint i=id.y*IH+id.x*32+lane;
    saved[i]=x[i];
}
kernel void ink_reset(device float *x [[buffer(0)]],device const float *saved [[buffer(1)]],
                      device float *bank [[buffer(2)]],ARGS,GRID){
    x+=id.y*IH;saved+=id.y*IH;bank+=id.y*IH;
    const uint stride=p[0]*IH;
    float inv=ink_rms(x,lane);
    for(uint j=lane;j<IH;j+=32){
        bank[5*stride+j]=bank[2*stride+j];
        bank[6*stride+j]=x[j]*inv;
        x[j]=saved[j];
    }
}

// Each query attends over a *single token's* block history, independently
// of the sequence attention and of the other queries.
template<uint count>
inline void ink_mix_width(device const float4 *bank,device const float4 *query,device float4 *mixed,
                          constant uint *p,uint2 id,uint lane){
    uint stride=p[0]*(IH/4);
    bank+=p[1]*stride+id.y*(IH/4);
    query+=p[3]*(IH/4);
    float prob[count]={0};
    #pragma unroll 6
    for(uint j=lane;j<IH/4;j+=32){
        float4 q=query[j];
        for(uint s=0;s<count;s++)prob[s]+=dot(bank[stride*s+j],q);
    }
    float peak=-INFINITY;
    for(uint s=0;s<count;s++){
        prob[s]=simd_sum(prob[s])*(1.f/48.f);
        peak=max(peak,prob[s]);
    }
    float sum=0;
    for(uint s=0;s<count;s++){prob[s]=exp(prob[s]-peak);sum+=prob[s];}
    #pragma unroll 6
    for(uint j=lane;j<IH/4;j+=32){
        float4 y=0;
        for(uint s=0;s<count;s++)y+=prob[s]*bank[stride*s+j];
        mixed[id.y*(IH/4)+j]=y/sum;
    }
}
kernel void ink_mix(device const float4 *bank [[buffer(0)]],device const float4 *query [[buffer(1)]],
                    device float4 *mixed [[buffer(2)]],ARGS,GRID){
    switch(p[2]){
        case 2: ink_mix_width<2>(bank,query,mixed,p,id,lane);break;
        case 3: ink_mix_width<3>(bank,query,mixed,p,id,lane);break;
        case 4: ink_mix_width<4>(bank,query,mixed,p,id,lane);break;
        default: ink_mix_width<5>(bank,query,mixed,p,id,lane);
    }
}
kernel void ink_ctrl_input(device const float *x [[buffer(0)]],device const float *message [[buffer(1)]],
                           device Act *out [[buffer(2)]],GRID){
    device const float *src=(id.x?message:x)+id.y*IH;
    out+=(id.y*2+id.x)*IH;
    float inv=ink_rms(src,lane);
    for(uint j=lane;j<IH/4;j+=32)
        reinterpret_cast<device Act4 *>(out)[j]=Act4(reinterpret_cast<device const float4 *>(src)[j]*inv);
}
// The two low-rank projections share a 64-wide input. A SIMD group
// consumes both weight rows once to control up to 8 different tokens.
kernel void ink_control(device const float *x [[buffer(0)]],device const float *msg [[buffer(1)]],
                        device const float *low [[buffer(2)]],device const float *gain [[buffer(3)]],
                        device const float *forget [[buffer(4)]],device float *out [[buffer(5)]],ARGS,
                        GRID,uint simd [[simdgroup_index_in_threadgroup]]){
    const uint channel=id.x*4+simd,base=channel*64+lane;
    float2 a=float2(gain[base],forget[base]), b=float2(gain[base+32],forget[base+32]);
    // Keep one result per lane, then run both nonlinearities only
    // once per batch instead of once per output element in lane zero.
    float2 row=0;
    for(uint i=0;i<8;i++){
        uint token=id.y*8+i;
        if(token>=p[0])break;
        uint offset=token*64+lane;
        float2 v=simd_sum(low[offset]*a+low[offset+32]*b);
        if(lane==i)row=v;
    }
    uint token=id.y*8+lane;
    if(lane<8 && token<p[0]){
        uint index=token*IH+channel;
        float2 control=tanh(row);
        out[index]=x[index]*(1.f-control.y)+msg[index]*control.x;
    }
}

kernel void ink_route(device const float *logit [[buffer(0)]],device const float *bias [[buffer(1)]],
                      device uint *ids [[buffer(2)]],device float *weights [[buffer(3)]],GRID){
    float raw[4],score[4];
    for(uint k=0;k<4;k++){
        uint i=32*k+lane;
        raw[k]=sigmoid(logit[id.y*128+i]);
        score[k]=raw[k]+bias[i];
    }
    float selected[8],total=0.f;
    for(uint k=0;k<8;k++){
        uint at=0;
        for(uint j=1;j<4;j++)if(score[j]>score[at])at=j;
        float best=simd_max(score[at]);
        uint found=simd_min(score[at]==best?32*at+lane:0xffffffffu);
        float value=simd_broadcast(raw[at],found%32);
        if(lane==found%32)score[at]=-INFINITY;
        selected[k]=value;
        total+=value;
        if(!lane)ids[id.y*8+k]=found;
    }
    if(lane<8)weights[id.y*8+lane]=8.f*selected[lane]/(total+1e-20f);
}
kernel void ink_situ(device const float *src [[buffer(0)]],device const uint *ids [[buffer(1)]],
                     device const float *scales [[buffer(2)]],device Act *dst [[buffer(3)]],GRID){
    const uint j=id.x*32+lane,slot=j/1152+id.y*8,col=j%1152;
    float scale=scales[ids[slot]];
    float gate=src[slot*2304+col]*scale,up=src[slot*2304+1152+col]*scale;
    float a=4.f*tanh(gate*.25f)*sigmoid(gate);
    dst[slot*1152+col]=Act(a*25.f*tanh(up*.04f));
}
kernel void ink_combine(device const float *src [[buffer(0)]],device const uint *ids [[buffer(1)]],
                        device const float *scales [[buffer(2)]],device const float *weights [[buffer(3)]],
                        device float *dst [[buffer(4)]],GRID){
    uint j=id.x*32+lane;float sum=0;
    for(uint k=0;k<8;k++){
        uint slot=id.y*8+k;
        sum+=src[slot*IH+j]*scales[ids[slot]]*weights[slot];
    }
    dst[id.y*IH+j]=sum;
}

// Every visit has its own causal history. In a tree only ancestors can
// supply earlier taps. A long prefill saves the last three rows separately.
inline float ink_conv(device const float *x,device const float *filter,device const float *dyn,
                      device float *ring,constant uint *paths,uint pos,uint n,uint row,uint j,
                      uint width,uint offset,bool dynamic){
    uint depth=depth_of(paths,row);
    float current=x[row*width+j],sum=0;
    if(n<=8)ring[((pos+row)%IR)*IC+offset+j]=current;
    for(uint lag=0;lag<4;lag++){
        if(pos+depth<lag)continue;
        float a=lag<=depth?x[ancestor(paths,row,depth-lag)*width+j]:
            ring[((pos+depth-lag)%IR)*IC+offset+j];
        float w=filter[4*j+3-lag];
        if(dynamic)w+=dyn[row*32+(j/128)*4+lag];
        sum+=w*a;
    }
    return (sum+current)*(dynamic?1.f/3.f:rsqrt(5.f));
}
kernel void ink_save(device const float *src [[buffer(0)]],device float *ring [[buffer(1)]],ARGS,GRID){
    uint j=id.x*32+lane,row=p[1]-3+id.y;
    ring[((p[0]+row)%IR)*IC+p[3]+j]=src[row*p[2]+j];
}
kernel void ink_residual(device const float *src [[buffer(0)]],device const float *conv [[buffer(1)]],
                         device float *ring [[buffer(2)]],device float *hidden [[buffer(3)]],ARGS,PATHS,GRID){
    uint j=id.x*32+lane,i=id.y*IH+j;
    float v=ink_conv(src,conv,src,ring,paths,p[0],p[1],id.y,j,IH,p[2],false);
    hidden[i]=p[3]?v:v+hidden[i];
}

kernel void ink_tap(device const float *x [[buffer(0)]],device Act *taps [[buffer(1)]],ARGS,GRID){
    uint j=id.x*32+lane;
    taps[(id.y*4+p[0])*IH+j]=Act(x[id.y*IH+j]);
}
kernel void ink_last_tap(device const Act *x [[buffer(0)]],device Act *taps [[buffer(1)]],GRID){
    uint j=id.x*32+lane;
    taps[(id.y*4+3)*IH+j]=x[id.y*IH+j];
}
// Drop padding before either argmax. The target softcap is applied here;
// draft edges get theirs only after the selector has added its correction.
kernel void ink_logits(device const float *src [[buffer(0)]],device float *out [[buffer(1)]],ARGS,GRID){
    uint j=id.x*32+lane;
    if(j>=200058)return;
    float v=src[id.y*201024+j];
    out[id.y*200058+j]=p[0]?30.f*tanh(v/30.f):v;
}
