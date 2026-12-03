
const uint lane=thread_index_in_simdgroup;
float s=mask[index] ? -INFINITY : headrow(w,x,uint(index),lane);
if(lane==0)lower[0]=s;
