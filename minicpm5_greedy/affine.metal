// Four 4-bit weights per halfword; powers of two shift dequantization to the input.
inline float dot16(const device ushort *w, thread const float *x) {
    float a=0;
    for (int i=0;i<4;++i) {
        ushort v=w[i];
        a += x[4*i]*float(v&15) + x[4*i+1]*float(v&240) +
             x[4*i+2]*float(v&3840) + x[4*i+3]*float(v&61440);
    }
    return a;
}
