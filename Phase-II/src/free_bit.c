/* CP2k. Exhaustive one-bit encoder. AVX512BW independent masks in signed 16-bit lanes.
   Up to 29 levels. One level anchored at 0 for complement symmetry. Rows can differ by task.
   Preconditions checked in the Python wrapper: 6 tasks of 41 actions, scores <= 29/level.
*/
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#ifdef APEX_AVX512
#include <immintrin.h>
#endif
#define QMAX 246
static inline int changes(unsigned x,int n){
    return __builtin_popcount((x^(x>>1))&((1u<<(n-1))-1));
}
static inline int pop(unsigned x){return __builtin_popcount(x);}
API int unrestricted(const int16_t *z,const int *off,int n,int start,int stop,int estimate,int candidate,int *dest){
    int u=off[6],best=estimate,win=candidate;
    int cnt=0,trans=changes((unsigned)win,n);
    int16_t sums[QMAX],full[QMAX];
    unsigned g=(unsigned)start^((unsigned)start>>1);
    if(n<6||n>29||start<0||stop>1<<(n-6)||stop<=start||off[0]||u>QMAX||u<1)return -1;
    for(int j=0;j<u;j++){
        int sum=0,v=0;
        for(int t=0;t<n;t++){
            int a=z[t*u+j];v+=a;
            if(t>=6&&(g&(1u<<(t-6))))sum+=a;
        }
        full[j]=(int16_t)v;sums[j]=(int16_t)sum;
    }
#ifdef APEX_AVX512
    __m512i low[QMAX];
    for(int j=0;j<u;j++){
        int16_t x[32];
        for(int k=0;k<32;k++){
            int a=0;
            for(int bit=0;bit<5;bit++)if(k&(1<<bit))a+=z[(bit+1)*u+j];
            x[k]=(int16_t)a;
        }
        low[j]=_mm512_loadu_si512(x);
    }
#endif
    for(int i=start;i<stop;i++){
        if(i!=start){
            int b=__builtin_ctz((unsigned)i);
            g^=1u<<b;
            const int16_t *q=z+(b+6)*u;
            int sign=2*(int)((g>>b)&1u)-1;
            for(int j=0;j<u;j++)sums[j]=(int16_t)(sums[j]+sign*q[j]);
        }
#ifdef APEX_AVX512
        __m512i value=_mm512_setzero_si512();
        for(int t=0;t<6;t++){
            __m512i first=_mm512_setzero_si512(),second=_mm512_setzero_si512();
            for(int j=off[t];j<off[t+1];j++){
                __m512i a=_mm512_add_epi16(low[j],_mm512_set1_epi16(sums[j]));
                __m512i b=_mm512_sub_epi16(_mm512_set1_epi16(full[j]),a);
                first=_mm512_max_epi16(first,a);
                second=_mm512_max_epi16(second,b);
            }
            value=_mm512_add_epi16(value,_mm512_add_epi16(first,second));
        }
        unsigned upper=_mm512_cmpgt_epi16_mask(value,_mm512_set1_epi16(best));
        if(upper){
            int16_t list[32];
            _mm512_storeu_si512(list,value);
            for(int j=0;j<32;j++)best=best<list[j]?list[j]:best;
            cnt=0;trans=n;
        }
        unsigned match=_mm512_cmpeq_epi16_mask(value,_mm512_set1_epi16(best));
        cnt+=pop(match);
        while(match&&trans>1){
            unsigned k=__builtin_ctz(match);
            unsigned test=(g<<6)|(k<<1);
            int score=changes(test,n);
            if(score<trans){win=(int)test;trans=score;}
            match&=match-1;
        }
#else
        for(unsigned k=0;k<32;k++){
            int val=0;
            for(int r=0;r<6;r++){
                int x=0,y=0;
                for(int j=off[r];j<off[r+1];j++){
                    int a=sums[j];
                    for(int bit=0;bit<5;bit++)if(k&(1u<<bit))a+=z[(bit+1)*u+j];
                    if(a>x)x=a;
                    if(full[j]-a>y)y=full[j]-a;
                }
                val+=x+y;
            }
            if(val>best){best=val;trans=n;cnt=0;}
            if(val==best){
                unsigned mask=(g<<6)|(k<<1);int d=changes(mask,n);
                cnt++;
                if(d<trans){win=(int)mask;trans=d;}
            }
        }
#endif
    }
    dest[0]=best;dest[1]=win;dest[2]=cnt;dest[3]=trans;
    return (stop-start)*32;
}
