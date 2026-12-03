
uint i=thread_position_in_grid.x, h=i/64,j=i%64;
uint src=h<32?h*256+j:8192+(h-32)*128+j;
float d=float(j)/64.0f;
float angle=float(pos)*metal::exp2(-d*as_type<float>(1102186281u));
float cs=metal::fast::cos(angle),sn=metal::fast::sin(angle);
float a=float(x[src]),b=float(x[src+64]);
if(h<32){
 q[h*128+j]=bfloat(a*cs-b*sn);
 q[h*128+64+j]=bfloat(a*sn+b*cs);
}else{
 k[(h-32)*128+j]=bfloat(a*cs-b*sn);
 k[(h-32)*128+64+j]=bfloat(a*sn+b*cs);
}
