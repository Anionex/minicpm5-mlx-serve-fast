
const uint row=thread_position_in_grid.x,lane=thread_index_in_simdgroup;
float hi=float(bfloat(float(guess[row])+margin[row]*max(float(length),1.e-16f)));
bool possible=!mask[row] && (hi>=float(lower)||!metal::isfinite(float(length))||!metal::isfinite(hi)||!metal::isfinite(float(lower)));
uint ballot=simd_sum(possible?(1u<<lane):0u);
float v=-INFINITY;
while(ballot){
    uint i=ctz(ballot),at=row-lane+i;
    float s=headrow(w,x,at,lane);
    if(lane==i)v=s;
    ballot&=ballot-1;
}
y[row]=v;
