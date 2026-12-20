/* Small independent streams for simulation. Deterministic on a fixed build.
   SplitMix64 recurrence after Steele, Lea & Flood (2014).
   Poisson inversion below 10. Hörmann's PTRS transformed rejection above it.
*/
#include <stdint.h>
#include <math.h>
typedef struct {
    uint64_t state;
    int spare;
    double gaussian;
} Source;
static inline uint64_t next_word(Source *s) {
    uint64_t z=(s->state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static inline double unif(Source *s){
    return ((double)(next_word(s)>>12)+.5)*(1./4503599627370496.);
}
static double gauss(Source *s){
    if(s->spare){s->spare=0;return s->gaussian;}
    double x,y,v;
    do{x=2.*unif(s)-1.;y=2.*unif(s)-1.;v=x*x+y*y;}while(v>=1.||v<=0.);
    double scale=sqrt(-2.*log(v)/v);
    s->gaussian=y*scale;s->spare=1;
    return x*scale;
}
static int pois(Source *s,double mu) {
    if(mu<=0.)return 0;
    if(mu<10.){
        double bound=exp(-mu),p=unif(s);
        int k=0;
        while(p>bound){p*=unif(s);++k;}
        return k;
    }
    const double b=.931+2.53*sqrt(mu),a=-.059+.02483*b;
    const double near=.9277-3.6224/(b-2.);
    const double inv=1.1239+1.1328/(b-3.4);
    for(;;){
        double u=unif(s)-.5, v=unif(s);
        double t=.5-fabs(u);
        double y=floor((2.*a/t+b)*u+mu+.43);
        if(y<0.||y>2147483646.)continue;
        if(t>=.07 && v<=near)return (int)y;
        if(t<.013&&v>t)continue;
        if(log(v*inv/(a/(t*t)+b))<=-mu+y*log(mu)-lgamma(y+1.))return (int)y;
    }
}
