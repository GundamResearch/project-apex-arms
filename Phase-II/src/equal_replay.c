/* CP2i. Replay the selection experiment via 32-bit population counts.
 * Outputs are bounded by 6*21*21, intermediate totals use signed int32.
 * The scalar path is a POPCNT control, the vector path needs AVX512VPOPCNTDQ.
 */
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#ifdef APEX_AVX512
#include <immintrin.h>
#define SELECT __attribute__((target("avx512vpopcntdq")))
#else
#define SELECT __attribute__((target("popcnt")))
#endif
API SELECT int match(const uint32_t *keys,int n,const int *alloc,const uint32_t *bits,const int *start,int rows,int16_t *delta,int16_t *known) {
    int i=0;
#ifdef APEX_AVX512
    for(;i+64<=n;i+=64){
        __m512i mask[4],a[4],b[4],m[4];
#pragma clang loop unroll(full)
        for(int k=0;k<4;k++){mask[k]=_mm512_loadu_si512(keys+i+16*k);a[k]=b[k]=_mm512_setzero_si512();}
        for(int j=0;j<29;j++){
            __m512i z=_mm512_set1_epi32(1<<j),v=_mm512_set1_epi32(alloc[j]);
#pragma clang loop unroll(full)
            for(int k=0;k<4;k++) a[k]=_mm512_mask_add_epi32(a[k],_mm512_test_epi32_mask(z,mask[k]),a[k],v);
        }
        for(int j=0;j<rows;j++){
#pragma clang loop unroll(full)
            for(int k=0;k<4;k++) m[k]=_mm512_setzero_si512();
            for(int t=start[j];t<start[j+1];t++){
                __m512i z=_mm512_set1_epi32((int)bits[t]);
#pragma clang loop unroll(full)
                for(int k=0;k<4;k++) m[k]=_mm512_max_epi32(m[k],_mm512_popcnt_epi32(_mm512_and_si512(mask[k],z)));
            }
#pragma clang loop unroll(full)
            for(int k=0;k<4;k++) b[k]=_mm512_add_epi32(b[k],m[k]);
        }
#pragma clang loop unroll(full)
        for(int k=0;k<4;k++) {
            _mm512_mask_cvtepi32_storeu_epi16(known+i+16*k,0xffff,a[k]);
            _mm512_mask_cvtepi32_storeu_epi16(delta+i+16*k,0xffff,_mm512_sub_epi32(a[k],b[k]));
        }
    }
#endif
    int end=i;
    for(;i<n;i++) {
        int a=0,b=0;
        for(int j=0;j<29;j++) a+=alloc[j]*((keys[i]>>j)&1);
        for(int j=0;j<rows;j++){
            int m=0;
            for(int t=start[j];t<start[j+1];t++) {
                int v=__builtin_popcount(bits[t]&keys[i]);
                m=m>v?m:v;
            }
            b+=m;
        }
        delta[i]=(int16_t)(a-b);known[i]=(int16_t)a;
    }
    return end;
}
