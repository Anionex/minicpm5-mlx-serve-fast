const uint i=thread_position_in_grid.x;
const ushort4 bits=((const device ushort4*)w)[i];
const ushort4 ex=(bits>>7)&ushort4(255);
const uchar4 sm=uchar4((bits&ushort4(127))|((bits>>8)&ushort4(128)));
low[i]=as_type<uint>(sm);
const ushort4 e=(ex-ushort4(108))&ushort4(15);
exponent[i]=e.x|(e.y<<4)|(e.z<<8)|(e.w<<12);
bool overflow=simd_any(any(ex<ushort4(108))||any(ex>ushort4(122)));
if(thread_index_in_simdgroup==0)exception[i/32]=uchar(overflow);
