// Eight adjacent weights from a GGML low-bit block. The read-only grids
// (bq-ops/grids) are shared by GEMV, prompt tiles and speculative MoE.
constant char IQ4_CODE[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
constant float FP4_CODE[8] = {0,.5f,1,1.5f,2,3,4,6};
struct Octet { float4 a,b; };

inline uint read_le16(device const uchar *p) {
    return *reinterpret_cast<device const ushort *>(p);
}
inline uint read_le32(device const uchar *p) {
    return as_type<uint>(*reinterpret_cast<device const packed_ushort2 *>(p));
}
inline float read_factor(device const uchar *p) {
    return float(as_type<half>(ushort(read_le16(p))));
}
// IQ2_XXS and IQ2_XS encode seven sign bits and an even parity bit.
// Expand them at compile time to one 0/1 byte per weight. All grid
// magnitudes are non-zero and below 128, so negating a byte by xor+1
// never carries into its neighbour.
struct Iq2Signs { uint2 bits[128]; };
constexpr Iq2Signs iq2_signs(){
    Iq2Signs table{};
    for(uint i=0;i<128;i++){
        uint mask=i;
        for(uint b=0;b<7;b++)mask^=((i>>b)&1)<<7;
        for(uint j=0;j<8;j++)table.bits[i][j/4]|=((mask>>j)&1)<<(8*(j%4));
    }
    return table;
}
constant constexpr auto IQ2_SIGNS=iq2_signs();

inline float4 sign_mask(uint mask) {
    return select(float4(1.f),float4(-1.f),(uint4(mask)&uint4(1,2,4,8))!=0);
}
// col is a multiple of 8. IQ blocks have 256 values; the smaller Q2_0
// and NVFP4 blocks have 64. No alignment beyond two bytes is assumed.
inline Octet decode_octet(device const uchar *row,uint col,uint kind,device const uchar *grids){
    Octet out;
    const uint i=(col%256)/8,g=i/4,t=i%4;
    if(kind==42){
        device const uchar *b=row+(col/64)*18;
        const uint q=read_le16(b+2+(col%64)/4);
        // Half has unit spacing at 1024. Insert each 2-bit code into
        // the mantissa, then subtract 1025 exactly. Scaling stays FP32.
        const ushort4 v=ushort4(q)>>ushort4(0,2,4,6);
        float d=read_factor(b);
        out.a=float4(as_type<half4>((v&ushort(3))|ushort(0x6400))-half(1025))*d;
        out.b=float4(as_type<half4>(((v>>8)&ushort(3))|ushort(0x6400))-half(1025))*d;
    }else if(kind==40){
        device const uchar *b=row+(col/64)*36;
        const uint part=(col%64)/16, s=b[part], e=(s>>3)&15;
        float d=s==127?0.f:(e?as_type<float>((e+120)<<23)*(1.f+float(s&7)*.125f):float(s&7)/512.f);
        for(uint j=0;j<4;j++){
            uint a=b[4+part*8+j]>>((i%2)*4);
            uint c=b[8+part*8+j]>>((i%2)*4);
            out.a[j]=FP4_CODE[a&7]*((a&8)?-d:d);
            out.b[j]=FP4_CODE[c&7]*((c&8)?-d:d);
        }
    }else if(kind==23){
        device const uchar *b=row+(col/256)*136;
        uint scale=((b[4+g/2]>>(4*(g%2)))&15u)|(((read_le16(b+2)>>(2*g))&3u)<<4);
        float d=read_factor(b)*(float(scale)-32.f);
        b+=8+g*16+(t%2)*8;
        for(uint j=0;j<4;j++){
            out.a[j]=float(IQ4_CODE[(b[j]>>(4*(t/2)))&15])*d;
            out.b[j]=float(IQ4_CODE[(b[j+4]>>(4*(t/2)))&15])*d;
        }
    }else if(kind==19){
        device const uchar *b=row+(col/256)*50;
        const uint bits=read_le16(b+34+2*g);
        uint idx=b[2+i]|(((bits>>(3*t))&7u)<<8);
        float d=read_factor(b)*float(1+2*((bits>>12)&7));
        float off=(bits&32768u)?-.125f:.125f;
        device const char4 *data=reinterpret_cast<device const char4 *>(grids+8*idx);
        out.a=(float4(data[0])+off)*d;
        out.b=(float4(data[1])+off)*d;
    }else{
        uint stride=kind==16?66:kind==17?74:kind==18?98:82;
        device const uchar *b=row+(col/256)*stride;
        uint idx,scale,mask;
        if(kind==16){
            uint2 words=as_type<uint2>(reinterpret_cast<device const packed_ushort4 *>(b+2)[g]);
            mask=(words.y>>(7*t))&127;
            scale=words.y>>28;
            idx=16384+8*((words.x>>(8*t))&255);
        }else if(kind==18){
            uint packed=read_le32(b+66+4*g);
            mask=(packed>>(7*t))&127;
            scale=packed>>28;
            idx=0;
        }else if(kind==17){
            uint h=read_le16(b+2+2*i);
            mask=h>>9;
            idx=18432+8*(h&511);
            scale=(b[66+g]>>(4*(t/2)))&15;
        }else{
            idx=22528+8*(b[2+i]|(((b[66+g]>>(2*t))&3)<<8));
            mask=b[34+i];
            scale=(b[74+g]>>(4*(t/2)))&15;
        }
        if(kind==16 || kind==17){
            float d=read_factor(b)*float(1+2*scale)*.125f;
            uint2 mag=*reinterpret_cast<device const uint2 *>(grids+idx);
            uint2 neg=IQ2_SIGNS.bits[mask];
            uint2 q=(mag^(neg*255u))+neg;
            return Octet{float4(as_type<char4>(q.x))*d,float4(as_type<char4>(q.y))*d};
        }
        if(kind==18)mask|=(popcount(mask)&1)<<7;
        uint l=kind==18?30720+4*b[2+2*i]:idx;
        uint h=kind==18?30720+4*b[3+2*i]:idx+4;
        float d=read_factor(b)*(.5f+float(scale))*(kind==18?.5f:.25f);
        out.a=float4(*reinterpret_cast<device const uchar4 *>(grids+l))*d*sign_mask(mask);
        out.b=float4(*reinterpret_cast<device const uchar4 *>(grids+h))*d*sign_mask(mask>>4);
    }
    return out;
}

inline float low_product(device const uchar *w,device const Act *x,device const uchar *grids,
                         uint cols,uint lane,uint kind) {
    float sum=0;
    for(uint col=lane*8;col<cols;col+=256){
        Octet q=decode_octet(w,col,kind,grids);
        device const Act4 *v=reinterpret_cast<device const Act4 *>(x+col);
        sum+=dot(q.a,float4(v[0]))+dot(q.b,float4(v[1]));
    }
    return sum;
}
