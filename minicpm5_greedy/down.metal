// Each SIMD group projects one expert into R consecutive hidden channels.
const int lane=thread_index_in_simdgroup;
const int e=simdgroup_index_in_threadgroup;
const int row0=int(threadgroup_position_in_grid.y)*R;
const int row=int(ids[e])*N+row0;
threadgroup float partial[17][R];
float acc[R]={0};
for(int j=lane*16;j<K;j+=512) {
    float xr[16];float sum=0;
    for(int i=0;i<16;i+=4){
        int z=e*K+j+i;
        float a=x[z],b=x[z+1],c=x[z+2],d=x[z+3];
        sum+=a+b+c+d;
        xr[i]=a;xr[i+1]=b/16.f;xr[i+2]=c/256.f;xr[i+3]=d/4096.f;
    }
    for(int r=0;r<R;++r){
        int group=(row+r)*(K/128)+j/128;
        acc[r]+=float(ds[group])*dot16((const device ushort*)dw+(row+r)*(K/4)+j/4,xr)+float(db[group])*sum;
    }
}
for(int r=0;r<R;++r){
    float v=simd_sum(acc[r]);if(lane==0)partial[e][r]=v*scores[e];
}
if(e==0){
    float shared[R]={0};
    for(int j=lane*16;j<K;j+=512) {
        float xr[16];float sum=0;
        for(int i=0;i<16;i+=4){int z=16*K+j+i;float a=x[z],b=x[z+1],c=x[z+2],d=x[z+3];sum+=a+b+c+d;
            xr[i]=a;xr[i+1]=b/16.f;xr[i+2]=c/256.f;xr[i+3]=d/4096.f;}
        for(int r=0;r<R;++r){int group=(row0+r)*(K/128)+j/128;
            shared[r]+=ss[group]*dot16((const device ushort*)sw+(row0+r)*(K/4)+j/4,xr)+sb[group]*sum;}
    }
    for(int r=0;r<R;++r){float v=simd_sum(shared[r]);if(lane==0)partial[16][r]=float(bfloat(v));}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(e==0 && lane<R){
    float v=0;
    for(int i=0;i<8;++i)v+=partial[i][lane]+partial[i+8][lane];
    y[row0+lane]=bfloat(bfloat(v*3.66f)+bfloat(partial[16][lane]));
}
