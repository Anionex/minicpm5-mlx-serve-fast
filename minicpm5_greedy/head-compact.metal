const int lane=thread_index_in_simdgroup;
const int row0=thread_position_in_grid.y*R;
float acc[R][T]={};
for (int j=lane*4;j<K;j+=128) {
    float4 h[T];
    for(int t=0;t<T;t++) h[t]=float4(((const device bfloat4*)x)[(t*K+j)/4]);
    for(int r=0;r<R;r++) {
        const uint base=(row0+r)*K+j;
        ushort4 bits;
        if(exception[base/128]){
            bits=((const device ushort4*)w)[base/4];
        }else{
            const ushort4 low4=ushort4(as_type<uchar4>(low[base/4]));
            const ushort code=exponent[base/4];
            const ushort4 ex=ushort4(code,code>>4,code>>8,code>>12)&ushort4(15);
            bits=(low4&ushort4(127))|((low4&ushort4(128))<<8)|((ex+108)<<7);
        }
        const float4 weights=float4(as_type<bfloat4>(bits));
        for(int t=0;t<T;t++) {
            for(int i=0;i<4;i++) acc[r][t]=fma(weights[i],h[t][i],acc[r][t]);
        }
    }
}
for(int r=0;r<R;r++) for(int t=0;t<T;t++) {
    float v=acc[r][t];
    for(ushort d=16;d>0;d>>=1) v+=simd_shuffle_down(v,d);
    if(!lane)y[t*N+row0+r]=bfloat(v);
}
