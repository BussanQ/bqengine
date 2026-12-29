#include <metal_stdlib>
using namespace metal;

// Qwen4-35B-A3B: 4 residual streams, 2048 channels each. The Rust loader
// validates this specialization before allocating any of the model buffers.
#define GRID uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
#define ARGS constant uint *p [[buffer(15)]]
#define PATHS constant uint *paths [[buffer(14)]]
// For branched verification, each word holds a depth and eight 3-bit physical
// row indices, from the anchor to the node. Committed keys never move here.
inline uint depth_of(constant uint *paths,uint row){
    return paths[0]?(paths[1+row]>>24):row;
}
inline uint ancestor(constant uint *paths,uint row,uint depth){
    return paths[0]?((paths[1+row]>>(3*depth))&7):depth;
}
inline uint physical(constant uint *paths,uint start,uint row,uint time){
    if(!paths[0] || time<start)return time;
    return start+ancestor(paths,row,time-start);
}
inline float sigmoid(float a) { return 1.f/(1.f+exp(-a)); }
inline float silu(float a) { return a*sigmoid(a); }
inline float rms(device const float *x,uint n,uint lane) {
    float v=0;
    for(uint i=lane;i<n;i+=32) v+=x[i]*x[i];
    return rsqrt(simd_sum(v)/float(n)+1e-6f);
}

kernel void tap(device const Act *input [[buffer(0)]],device Act *features [[buffer(1)]],ARGS,GRID){
    uint j=id.x*32+lane;
    features[(id.y*5+p[0])*2048+j]=input[id.y*2048+j];
}

// Each SIMD reduces 128 channels. A single barrier makes all sixteen
// partial sums available to every group, independent of batch width.
template<typename T>
inline void normalize_row(device const float4 *x,device const float4 *weight,device T *out,
                          constant uint *p,uint2 id,uint lane,uint simd,threadgroup float *partial) {
    const uint j=simd*32+lane,i=(id.y*p[0]+id.x)*512+j;
    float4 v=x[i];
    float sum=simd_sum(dot(v,v));
    if(!lane)partial[simd]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(lane<16?partial[lane]:0.f);
    out[i]=T(v*rsqrt(sum/2048.f+1e-6f)*weight[id.x*512+j]);
}
#define NORM_KERNEL(NAME,T) kernel void NAME(device const float4 *x [[buffer(0)]],device const float4 *weight [[buffer(1)]], \
    device T *out [[buffer(2)]],ARGS,GRID,uint simd [[simdgroup_index_in_threadgroup]]){ \
    threadgroup float partial[16];normalize_row(x,weight,out,p,id,lane,simd,partial);}
NORM_KERNEL(normalize,Act4)
NORM_KERNEL(float_norm,float4)

kernel void pack_ple(device const float4 *x [[buffer(0)]],device Act4 *out [[buffer(1)]],GRID){
    uint i=id.y*512+id.x*32+lane;
    out[i]=Act4(x[i]);
}

kernel void hc_activate(device const float *lo [[buffer(0)]], device Act *active [[buffer(1)]],
                        device float *inject [[buffer(2)]], ARGS, GRID) {
    const uint i=id.x*32+lane;
    active[id.y*256+i]=Act(silu(lo[id.y*p[0]+i]*.25f));
    if (i<4 && p[0]==260) inject[id.y*4+i]=2*sigmoid(lo[id.y*260+256+i]*.25f);
}
kernel void hc_mix(device const Act *x [[buffer(0)]], device const float *gate [[buffer(1)]],
                   device Act *out [[buffer(2)]], GRID) {
    uint i=id.x*32+lane;
    float a=0;
    for(uint h=0;h<4;h++){
        uint j=id.y*8192+h*2048+i;
        a+=float(x[j])*sigmoid(gate[j]);
    }
    out[id.y*2048+i]=Act(a*.25f);
}
kernel void inject(device float *residual [[buffer(0)]], device const float *value [[buffer(1)]],
                   device const float *scale [[buffer(2)]], GRID) {
    uint i=id.x*32+lane;
    float v=value[id.y*2048+i];
    for(uint h=0;h<4;h++)residual[id.y*8192+h*2048+i]+=v*scale[id.y*4+h];
}

kernel void ple_gate(device const float *key [[buffer(0)]], device const float *query [[buffer(1)]],
                     device const float *value [[buffer(2)]], device float *out [[buffer(3)]], GRID) {
    const uint base=(id.y*4+id.x)*2048;
    float a=0;
    for(uint j=lane;j<2048;j+=32) a+=key[base+j]*query[base+j];
    const float v=simd_sum(a)*rsqrt(2048.f);
    const float g=sigmoid(sign(v)*sqrt(max(abs(v),1e-6f)));
    for(uint j=lane;j<2048;j+=32)out[base+j]=value[id.y*2048+j]*g;
}
// Only short batches can write directly to the ring without racing reads of
// the committed prefix. Long chunks commit their last live rows in a second pass.
kernel void commit_taps(device const float *x [[buffer(0)]],device float *history [[buffer(1)]],ARGS,GRID){
    uint row=p[1]+id.y,j=id.x*32+lane;
    history[((p[0]+row)%BQ_RING)*8192+j]=x[row*p[2]+j];
}
inline float causal(device const float *x,device float *history,device const float *w,
                    uint j,uint row,uint start,uint dilation,uint stride,constant uint *paths,uint n){
    const uint depth=depth_of(paths,row),pos=start+depth;
    if(n+9<=BQ_RING)history[((start+row)%BQ_RING)*8192+j]=x[row*stride+j];
    float v=0;
    for(uint t=0;t<4;t++){
        uint back=t*dilation;
        if(back<=pos){
            float a=back<=depth?x[ancestor(paths,row,depth-back)*stride+j]:history[((pos-back)%BQ_RING)*8192+j];
            v+=a*w[j*4+3-t];
        }
    }
    return silu(v);
}
kernel void ple_add(device float *residual [[buffer(0)]],device const float *gated [[buffer(1)]],
                    device const float *norm [[buffer(2)]],device float *history [[buffer(3)]],
                    device const float *conv [[buffer(4)]],ARGS,PATHS,GRID){
    uint j=id.x*32+lane,i=id.y*8192+j;
    residual[i]+=gated[i]+causal(norm,history,conv,j,id.y,p[0],3,8192,paths,p[1]);
}

kernel void gdn_conv(device const float *qkvz [[buffer(0)]],device float *history [[buffer(1)]],
                     device const float *conv [[buffer(2)]],device float *out [[buffer(3)]],ARGS,PATHS,GRID){
    const uint j=id.x*128+lane;
    float sum=0, v[4];
    for(uint i=0;i<4;i++){
        v[i]=causal(qkvz,history,conv,j+i*32,id.y,p[0],1,12288,paths,p[1]);
        sum+=v[i]*v[i];
    }
    float inv=rsqrt(simd_sum(sum)+1e-6f);
    if(id.x>=32)inv=1;
    if(id.x<16)inv*=rsqrt(128.f);
    for(uint i=0;i<4;i++)out[id.y*8192+j+i*32]=v[i]*inv;
}

// When a long linear copy is rejected early, rebuilding the recurrent
// state needs just the normalized QKV and BA inputs for the first eight rows.
kernel void remember_delta(device const float *qkv [[buffer(0)]],device const float *ba [[buffer(1)]],
                           device float *saved [[buffer(2)]],ARGS,GRID){
    uint i=id.x*32+lane;
    saved+=p[0]*p[1]*8256;
    saved[id.y*8192+i]=qkv[id.y*8192+i];
    if(i<64)saved[p[1]*8192+id.y*64+i]=ba[id.y*64+i];
}

// Four independent columns share the same query, key and decay. The ring
// cursor can rotate after committing a branch without copying any matrices.
kernel void delta(device const float *qkv [[buffer(0)]], device const float *ba [[buffer(1)]],
                  device const float *a [[buffer(2)]],device const float *bias [[buffer(3)]],
                  device float4 *state [[buffer(4)]],device float *out [[buffer(5)]],ARGS,PATHS,GRID){
    const uint col=id.x*4,h=col/128,j=col*32+lane;
    const uint cursor=p[0]+p[4],slots=p[1],n=p[2];
    // Mode 0 commits the final state. Mode 1 writes rollback states.
    // Modes 2+layer replay a saved prefix starting at the untouched cursor.
    const bool verify=p[3]==1;
    if(p[3]>=2){
        qkv+=(p[3]-2)*slots*8256;
        ba=qkv+slots*8192;
    }
    float4 s[4];
    for(uint z=0;z<4;z++)s[z]=p[0]?state[(cursor%slots)*131072+j+z*32]:float4(0);
    for(uint t=0;t<n;t++){
        if(paths[0] && t){
            uint parent=ancestor(paths,t,depth_of(paths,t)-1);
            if(parent+1!=t)for(uint z=0;z<4;z++)s[z]=state[((cursor+parent+1)%slots)*131072+j+z*32];
        }
        // The GGUF conversion tiles value heads over the 16 Q/K heads.
        device const float4 *q=reinterpret_cast<device const float4 *>(qkv+t*8192)+(h%16)*32;
        float4 query=q[lane],k=q[512+lane];
        float u=ba[t*64+32+h]+bias[h];
        float decay=exp(a[h]*(max(0.f,u)+log(1.f+exp(-abs(u))))),beta=sigmoid(ba[t*64+h]);
        for(uint z=0;z<4;z++){
            s[z]*=decay;
            const float err=qkv[t*8192+4096+col+z]-simd_sum(dot(s[z],k));
            s[z]+=k*(err*beta);
            float v=simd_sum(dot(s[z],query));
            if(!lane)out[t*4096+col+z]=v;
            if(verify && (n<=slots || t>=slots))state[((cursor+t+1)%slots)*131072+j+z*32]=s[z];
        }
    }
    if(!verify)for(uint z=0;z<4;z++)state[((cursor+n)%slots)*131072+j+z*32]=s[z];
}
kernel void delta_gate(device const float *x [[buffer(0)]],device const float *weight [[buffer(1)]],
                       device const float *qkvz [[buffer(2)]],device Act *out [[buffer(3)]],GRID){
    uint base=id.y*4096+id.x*128;
    float inv=rms(x+base,128,lane);
    for(uint i=lane;i<128;i+=32){
        uint j=base+i;
        out[j]=Act(x[j]*inv*weight[i]*sigmoid(qkvz[id.y*12288+8192+id.x*128+i]));
    }
}

kernel void route8(device const float *logits [[buffer(0)]],device uint *indices [[buffer(1)]],
                   device float *weights [[buffer(2)]],GRID){
    float score[8],top[8],sum=0;
    for(uint j=0;j<8;j++)score[j]=logits[id.y*256+lane+j*32];
    float peak=0;
    for(uint k=0;k<8;k++){
        float best=-INFINITY;uint pick=0;
        for(uint j=0;j<8;j++){if(score[j]>best){best=score[j];pick=j;}}
        float v=simd_max(best);
        uint expert=simd_min(best==v?lane+pick*32:256u);
        if(k==0)peak=v;
        top[k]=exp(v-peak);sum+=top[k];
        if(lane==expert%32)score[pick]=-INFINITY;
        if(!lane) indices[id.y*8+k]=min(expert,255u);
    }
    if(lane<8)weights[id.y*8+lane]=top[lane]/sum;
}
kernel void swiglu(device const float *gate [[buffer(0)]],device const float *up [[buffer(1)]],
                   device Act *out [[buffer(2)]],ARGS,GRID){
    const uint j=id.y*p[0]+id.x*32+lane;
    out[j]=Act(silu(gate[j])*up[j]);
}
kernel void moe_mix(device const float *routed [[buffer(0)]],device const float *weights [[buffer(1)]],
                    device const float *shared [[buffer(2)]],device const float *gate [[buffer(3)]],
                    device float *out [[buffer(4)]],GRID){
    const uint i=id.x*32+lane, j=id.y*2048+i;
    float a=shared[j]*sigmoid(gate[id.y]);
    for(uint r=0;r<8;r++)a+=routed[(id.y*8+r)*2048+i]*weights[id.y*8+r];
    out[j]=a;
}
