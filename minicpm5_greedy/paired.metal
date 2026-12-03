const int lane=thread_index_in_simdgroup;
const int row0=int(thread_position_in_grid.y)*R;
const int e=int(thread_position_in_grid.z);
const bool shared=(e==16);
const int row=shared ? row0 : int(ids[e])*N+row0;
const device uint* gweight=shared ? sgw : gw;
const device uint* uweight=shared ? sgw+N*(K/8) : uw;
const device float* gscale=shared ? sgs : gs;
const device float* uscale=shared ? sgs+N*(K/128) : us;
const device float* gbias=shared ? sgb : gb;
const device float* ubias=shared ? sgb+N*(K/128) : ub;
float g[R]={0},u[R]={0};
for (int j=lane*16;j<K;j+=512) {
    float xr[16]; float sum=0;
    for(int i=0;i<16;i+=4){
        float x0=x[j+i],x1=x[j+i+1],x2=x[j+i+2],x3=x[j+i+3];
        sum+=x0+x1+x2+x3;
        xr[i]=x0;xr[i+1]=x1/16.f;xr[i+2]=x2/256.f;xr[i+3]=x3/4096.f;
    }
    for(int r=0;r<R;++r){
        const int group=(row+r)*(K/128)+j/128;
        const int off=(row+r)*(K/4)+j/4;
        g[r]+=gscale[group]*dot16((const device ushort*)gweight+off,xr)+gbias[group]*sum;
        u[r]+=uscale[group]*dot16((const device ushort*)uweight+off,xr)+ubias[group]*sum;
    }
}
for(int r=0;r<R;++r){
    float a=simd_sum(g[r]),b=simd_sum(u[r]);
    if(lane==0){float sy=1.f/(1.f+metal::precise::exp(metal::abs(a)));
        if(shared){bfloat aa=bfloat(a),bb=bfloat(b); bfloat sigmoid=tab[as_type<ushort>(aa)]; y[e*N+row0+r]=float(bfloat(bfloat(aa*sigmoid)*bb));}else y[e*N+row0+r]=(a*(a<0?sy:1.f-sy))*b;}
}
