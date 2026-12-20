/* PROJECT APEX. Optional FP64 integrator for fixed phenotype grids.
 * Pure reference implementation is in population.py and ecology.py.
 * Inputs have Q = G * D. Consumer cells contiguous in z, then h, then x.
 * Compile either scalar or explicit AVX-512. One independent experiment per call.
 */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#ifdef APEX_AVX512
#include <immintrin.h>
#endif

/* Each evaluation is a complete per-phenotype per-resource hazard, not a simulation. */
API int backend(void) {
#ifdef APEX_AVX512
 return 512;
#else
 return 0;
#endif
}
static inline double sum(const double* a,int n) {
 double s=0.;for(int i=0;i<n;++i)s+=a[i];return s;
}
static void diffuse(double * restrict dst, const double * restrict in, int n, int stride, int width, double c) {
 const int slab=stride*width;
 if(n<=0||stride<=0||width<=0)return;
 int i=0;
#ifdef APEX_AVX512
 if(stride==1 && width%8==0){
    const __m512d k=_mm512_set1_pd(c);
    for(int base=0;base<n;base+=slab){
       for(int o=0;o<width;o+=8){
           i=base+o;
           const __m512d q=_mm512_loadu_pd(in+i);
           const __m512d l=o?_mm512_loadu_pd(in+i-1):_mm512_permutexvar_pd(_mm512_set_epi64(6,5,4,3,2,1,0,0),q);
           const __m512d r=o+8<width?_mm512_loadu_pd(in+i+1):_mm512_permutexvar_pd(_mm512_set_epi64(7,7,6,5,4,3,2,1),q);
           _mm512_storeu_pd(dst+i,_mm512_fmadd_pd(k,_mm512_add_pd(_mm512_sub_pd(l,q),_mm512_sub_pd(r,q)),q));
       }
    }
    return;
 }
#endif
 for(int base=0;base<n;base+=slab){
    for(int a=0;a<width;++a){
       int start=base+a*stride;
       const int lo=a>0?-stride:0;
       const int hi=a+1<width?stride:0;
       i=start;
#ifdef APEX_AVX512
       const __m512d k=_mm512_set1_pd(c);
       for(;i+8<=start+stride;i+=8){
          const __m512d q=_mm512_loadu_pd(in+i);
          const __m512d l=_mm512_loadu_pd(in+i+lo);
          const __m512d r=_mm512_loadu_pd(in+i+hi);
          _mm512_storeu_pd(dst+i,_mm512_fmadd_pd(k,_mm512_add_pd(_mm512_sub_pd(l,q),_mm512_sub_pd(r,q)),q));
       }
#endif
       for(;i<start+stride;++i) dst[i]=in[i]+c*((in[i+lo]-in[i])+(in[i+hi]-in[i]));
    }
 }
}
static void energy_dot(int N,int Q,const double * restrict edible,const double * restrict stock,double * restrict out){
 int i=0;
#ifdef APEX_AVX512
 for(;i+32<=N;i+=32){
   __m512d a=_mm512_setzero_pd(),b=a,c=a,d=a;
   for(int j=0;j<Q;++j){
     const double *r=edible+j*N+i;
     const __m512d k=_mm512_set1_pd(stock[j]);
     a=_mm512_fmadd_pd(_mm512_loadu_pd(r),k,a);
     b=_mm512_fmadd_pd(_mm512_loadu_pd(r+8),k,b);
     c=_mm512_fmadd_pd(_mm512_loadu_pd(r+16),k,c);
     d=_mm512_fmadd_pd(_mm512_loadu_pd(r+24),k,d);
   }
   _mm512_storeu_pd(out+i,a);_mm512_storeu_pd(out+i+8,b);
   _mm512_storeu_pd(out+i+16,c);_mm512_storeu_pd(out+i+24,d);
 }
#endif
 for(;i<N;++i){
   double v=0;
   for(int j=0;j<Q;++j)v+=edible[j*N+i]*stock[j];
   out[i]=v;
 }
}
static double debit(int N,const double * restrict x,const double * restrict y){
 int i=0;double r=0;
#ifdef APEX_AVX512
 __m512d a=_mm512_setzero_pd(),b=a,c=a,d=a;
 for(;i+32<=N;i+=32){
   a=_mm512_fmadd_pd(_mm512_loadu_pd(x+i),_mm512_loadu_pd(y+i),a);
   b=_mm512_fmadd_pd(_mm512_loadu_pd(x+i+8),_mm512_loadu_pd(y+i+8),b);
   c=_mm512_fmadd_pd(_mm512_loadu_pd(x+i+16),_mm512_loadu_pd(y+i+16),c);
   d=_mm512_fmadd_pd(_mm512_loadu_pd(x+i+24),_mm512_loadu_pd(y+i+24),d);
 }
 r=_mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a,b),_mm512_add_pd(c,d)));
#endif
 for(;i<N;++i)r+=x[i]*y[i];
 return r;
}
/* caller validates lengths, mode, indices and bounds. No process-global state. */
API int epoch(const int32_t* dims,const double* pars,const double* strike,const double* edible,
const double* demand,const double* cap,const double* K,const double* growth,const double* src,
const double* renewal,const double* td,const double* initial,const int32_t* times,
double* states,double* last) {
 const int nx=dims[0],nh=dims[1],nz=dims[2],d=dims[3],g=dims[4],T=dims[5],nt=dims[6],mode=dims[7];
 const int n=nx*nh*nz,q=d*g;
 const double surv=pars[0],beta=pars[1],comp=pars[2],imm=pars[3];
 const int ext=(mode==2||mode==3||mode==4);
 double* mem=(double*)malloc((size_t)(4*n+4*q)*sizeof(double));
 if(!mem)return -1;
 double *P=mem,*scratch=P+n,*food=scratch+n,*fac=food+n,*R=fac+n,*Z=R+q,*newR=Z+q,*ed=newR+q;
 memcpy(P,initial,n*sizeof(double));memcpy(R,initial+n,q*sizeof(double));
 int write=0;
 int jump[3]={nh*nz,nz,1};
 for(int t=0;t<=T;++t){
    if(write<nt&&t==times[write]){
       double* to=states+(size_t)write*(n+q);
       memcpy(to,P,n*sizeof(double));memcpy(to+n,R,q*sizeof(double));++write;
    }
    if(t==T)break;
    const double *supply=K+t*g;
    const double numbers=sum(P,n);
    if(!isfinite(numbers)||numbers<=0.){free(mem);return t+1;}
    if(ext)for(int j=0;j<q;++j)R[j]=supply[j/d]*src[j%d];
    energy_dot(n,q,edible,R,food);
    int i=0;
    const double common=1.+(ext?0.:comp*numbers);
#ifdef APEX_AVX512
    for(;i+8<=n;i+=8){
       const __m512d r=_mm512_add_pd(_mm512_set1_pd(common),_mm512_div_pd(_mm512_loadu_pd(food+i),_mm512_loadu_pd(cap+i)));
       _mm512_storeu_pd(fac+i,_mm512_div_pd(_mm512_loadu_pd(P+i),r));
    }
#endif
    for(;i<n;++i)fac[i]=P[i]/(common+food[i]/cap[i]);
    if(!ext){
       for(int j=0;j<q;++j){
          const double h=debit(n,fac,strike+n*j);
          Z[j]=R[j]*exp(-h);
          ed[j]=R[j]*(h>0?-expm1(-h)/h:1.);
       }
       energy_dot(n,q,edible,ed,food);
       for(int b=0;b<g;++b){
          const int o=d*b;
          double scale=1./(1.+renewal[b]*sum(Z+o,d)/supply[b]);
          for(int k=o;k<o+d;++k)Z[k]*=growth[k]*scale;
          for(int j=0;j<d;++j){
             double val=(mode==6)?Z[o+j]:debit(d,Z+o,td+j*d);
             newR[o+j]=(1.-imm)*val+imm*supply[b]*src[j];
          }
          if(mode==1){
             double stock=sum(newR+o,d);
             for(int j=0;j<d;++j)newR[o+j]=stock*src[j];
          }
       }
       memcpy(R,newR,q*sizeof(double));
    }
    i=0;
    if(mode==4){memcpy(scratch,P,n*sizeof(double));i=n;}
#ifdef APEX_AVX512
    if(beta==1.)for(;i+8<=n;i+=8){
        __m512d q=_mm512_mul_pd(_mm512_loadu_pd(fac+i),_mm512_div_pd(_mm512_loadu_pd(food+i),_mm512_loadu_pd(demand+i)));
        _mm512_storeu_pd(scratch+i,_mm512_fmadd_pd(_mm512_set1_pd(1.-surv),q,_mm512_mul_pd(_mm512_set1_pd(surv),_mm512_loadu_pd(P+i))));
    }
#endif
    for(;i<n;++i){
        double intake=food[i]/demand[i];
        if(beta==1.)scratch[i]=P[i]*surv+(1.-surv)*fac[i]*intake;
        else scratch[i]=(P[i]>0.)?P[i]*(surv+(1.-surv)*pow(fac[i]*intake/P[i],beta)):0.;
    }
    if(mode==7){
       double ratio=sum(scratch,n)/numbers;
       for(i=0;i<n;++i)P[i]*=ratio;
       continue;
    }
    double *from=scratch,*to=P;
    if(mode!=3&&mode!=5){
       for(int ax=0;ax<3;++ax)for(int j=0;j<dims[8+ax];++j){
          diffuse(to,from,n,jump[ax],dims[ax],pars[4+ax]);
          double* tmp=to;to=from;from=tmp;
       }
    }
    if(from!=P)memcpy(P,from,n*sizeof(double));
    if(ext){
       const double ratio=numbers/sum(P,n);
       for(i=0;i<n;++i)P[i]*=ratio;
    }
 }
 memcpy(last,P,n*sizeof(double));memcpy(last+n,R,q*sizeof(double));
 free(mem);
 return (write==nt)?0:-2;
}