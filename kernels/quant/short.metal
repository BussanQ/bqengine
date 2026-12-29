// A tall reduction with only 64-512 output channels leaves most of the GPU
// idle when divided into the usual 32-row tiles. Split K across eight SIMD
// groups here, with a fixed reduction independent of verification width.
template<uint K,bool Padded>
inline void short_projection(device const uchar *w,device const Act *x,device float *y,
                             constant uint *p,uint2 group,uint lane,uint simd,threadgroup float *partial){
    const uint cols=p[0],rows=p[1],r=group.x*8,t=group.y*8;
    const uint i=tile_row(lane),j=tile_col(lane);
    device const uchar *row=w+min(r+i,rows-1)*p[2];
    const uint live=p[5]-t;
    x+=(p[4]+t)*cols;
    simdgroup_float8x8 acc(0.f);
    for(uint block=simd;block<cols/32;block+=8){
        ActTile a[4];simdgroup_float8x8 b[4];
        for(uint u=0;u<4;u++){
            uint col=block*32+u*8;
            // The full tile path also works for a padded input allocation.
            if(Padded)simdgroup_load(a[u],x+col,cols,ulong2(0),true);
            else{
                a[u].thread_elements()[0]=x[min(j,live-1)*cols+col+i];
                a[u].thread_elements()[1]=x[min(j+1,live-1)*cols+col+i];
            }
            float2 v;
            if(K==8){
                device const uchar *q=row+block*34;
                v=float2(*reinterpret_cast<device const packed_char2 *>(q+2+u*8+j))*float(*reinterpret_cast<device const half *>(q));
            }else if(K==0)v=*reinterpret_cast<device const float2 *>(row+4*(col+j));
            else v=float2(*reinterpret_cast<device const bfloat2 *>(row+2*(col+j)));
            b[u].thread_elements()[0]=v.x;b[u].thread_elements()[1]=v.y;
        }
        for(uint u=0;u<4;u++)simdgroup_multiply_accumulate(acc,b[u],a[u],acc);
    }
    simdgroup_store(acc,partial+simd*64,8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd==0 && r+i<rows && t+j<p[5]){
        float2 v(0);
        for(uint s=0;s<8;s++)v+=reinterpret_cast<threadgroup float2 *>(partial)[s*32+i*4+j/2];
        y[(t+j)*rows+r+i]=v.x;
        if(t+j+1<p[5])y[(t+j+1)*rows+r+i]=v.y;
    }
}
#define SHORT_PROJECTION(K) kernel void short_mm##K(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant uint *p [[buffer(15)]],uint2 group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){ \
    threadgroup float partial[512]; \
    if(p[6])short_projection<K,true>(w,x,y,p,group,lane,simd,partial); \
    else short_projection<K,false>(w,x,y,p,group,lane,simd,partial);}
SHORT_PROJECTION(0)
SHORT_PROJECTION(8)
SHORT_PROJECTION(30)
