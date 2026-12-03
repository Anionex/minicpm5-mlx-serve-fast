
inline float headrow(const device bfloat* w,const device bfloat* x,uint row,uint lane){
    float a=0.f;
    for(uint j=lane*4;j<2048;j+=128){
        float4 h=float4(((const device bfloat4*)x)[j/4]);
        float4 v=float4(((const device bfloat4*)w)[row*512+j/4]);
        for(uint z=0;z<4;z++)a=fma(h[z],v[z],a);
    }
    for(ushort d=16;d;d>>=1)a+=simd_shuffle_down(a,d);
    return simd_broadcast_first(float(bfloat(a)));
}
