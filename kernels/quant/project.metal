// One SIMD group produces one row. For MoE, p[4] is the number of routed experts
// and p[5] distinguishes one shared input from independent down-projection inputs.

inline float half_at(device const uchar *p) {
    return float(*reinterpret_cast<device const half *>(p));
}
inline float4 dot_input(device const Act *x) {
    return float4(x[0],x[1],x[2],x[3]);
}
inline float q8_product(device const uchar *row, device const Act *x, uint cols, uint lane) {
    float acc = 0;
    for (uint b=lane/4; b<cols/32; b+=8) {
        const uint j=(lane%4)*8;
        device const uchar *p=row+b*34;
        device const packed_char4 *q=reinterpret_cast<device const packed_char4 *>(p+2+j);
        device const Act *v=x+b*32+j;
        acc += half_at(p)*(dot(float4(q[0]),dot_input(v))+dot(float4(q[1]),dot_input(v+4)));
    }
    return acc;
}
inline float k_product(device const uchar *row, device const Act *x, uint cols, uint lane, bool five) {
    float acc=0;
    const uint pair=lane/8, j=(lane%8)*4;
    for(uint i=0; i<cols/256; i++) {
        device const uchar *p=row+i*(five?176:144);
        device const Act *v=x+i*256+pair*64+j;
        const float2 d=float2(half_at(p),half_at(p+2));
        const float2 lo=d*scale_min(p+4,pair*2), hi=d*scale_min(p+4,pair*2+1);
        uchar4 bits=uchar4(*reinterpret_cast<device const packed_uchar4 *>(p+(five?48:16)+pair*32+j));
        uchar4 a=bits&15, b=bits>>4;
        if(five){
            uchar4 high=uchar4(*reinterpret_cast<device const packed_uchar4 *>(p+16+j))>>(pair*2);
            a|=(high&1)<<4;b|=(high&2)<<3;
        }
        acc+=dot(float4(a)*lo.x-lo.y,dot_input(v))+dot(float4(b)*hi.x-hi.y,dot_input(v+32));
    }
    return acc;
}
inline float q6_product(device const uchar *row, device const Act *x, uint cols, uint lane) {
    float acc=0;
    const uint j=lane%16*4, h=lane/16;
    for(uint i=0;i<cols/256;i++) {
        device const uchar *p=row+i*210;
        device const Act *v=x+i*256+128*h+j;
        const uchar4 low=uchar4(*reinterpret_cast<device const packed_uchar4 *>(p+h*64+j));
        const uchar4 high=uchar4(*reinterpret_cast<device const packed_uchar4 *>(p+128+32*h+j%32))>>(2*(j/32));
        const float4 a=float4((low&15)|((high&3)<<4))-32.0f;
        const float4 b=float4((low>>4)|(high&48))-32.0f;
        device const char *sc=reinterpret_cast<device const char *>(p+192)+8*h+j/16;
        acc+=half_at(p+208)*(float(sc[0])*dot(a,dot_input(v))+float(sc[4])*dot(b,dot_input(v+64)));
    }
    return acc;
}
inline float flat_product(device const uchar *row,device const Act *x,uint cols,uint lane,uint kind){
    float acc=0;
    for(uint i=lane;i<cols;i+=32){
        float w;
        if(kind==0)w=reinterpret_cast<device const float *>(row)[i];
        else if(kind==1) w=half_at(row+2*i);
        else if(kind==30) w=as_type<float>(uint(reinterpret_cast<device const ushort *>(row)[i])<<16);
        else {
            device const uchar *p=row+(i/32)*18;
            uint q=(p[2+i%16]>>(4*((i/16)%2)))&15;
            w=half_at(p)*(kind==20?float(IQ4_CODE[q]):float(q)-8);
        }
        acc+=w*float(x[i]);
    }return acc;
}

kernel void project(device const uchar *w [[buffer(0)]],device const Act *x [[buffer(1)]],
                    device float *out [[buffer(2)]],device const uint *route [[buffer(3)]],
                    device const uchar *grids [[buffer(13)]],constant uint *p [[buffer(15)]],uint2 id [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint cols=p[0], rows=p[1],stride=p[2],kind=p[3];
    const uint slot=id.y;
    const uint expert=p[4]?route[slot]:0;
    const uint token=(p[4] && !p[5])?slot/p[4]:slot;
    device const Act *v=x+(token+p[6])*cols;
    device const uchar *row=w+(size_t(expert)*rows+id.x)*stride;
    float sum;
    switch(kind){
        case 8:sum=q8_product(row,v,cols,lane);break;
        case 12:sum=k_product(row,v,cols,lane,false);break;
        case 13:sum=k_product(row,v,cols,lane,true);break;
        case 14:sum=q6_product(row,v,cols,lane);break;
        case 16:case 17:case 18:case 19:case 22:case 23:case 40:case 42:
            sum=low_product(row,v,grids,cols,lane,kind);break;
        default:sum=flat_product(row,v,cols,lane,kind);break;
    }
    sum=simd_sum(sum);
    if(!lane)out[slot*rows+id.x]=sum;
}
