// One CTA per ecological history. One thread per type in a strided loop.
// Pure synchronous update, log-mass × cranial scale × distal residual,
// plus a defence distribution for each resource size.
#ifndef REAL
#define REAL float
#endif
using R = REAL;
#ifdef WIDE
#define EXP exp
#define EXPM1 expm1
#define POW pow
#else
#define EXP expf
#define EXPM1 expm1f
#define POW powf
#endif
__device__ __forceinline__ R sum_warp(R x){
    #pragma unroll
    for (int i=16;i;i>>=1) x+=__shfl_down_sync(0xffffffff,x,i);
    return x;
}
extern "C" __global__ __launch_bounds__(256,1) void replay(
 const R* __restrict__ S, const R* __restrict__ E, const R* __restrict__ coeff,
 const R* __restrict__ inputs, const int* __restrict__ owner,
 const R* __restrict__ initial, R* __restrict__ dest,
 const int steps, const int offset, const int schedule_stride) {
    const int t=threadIdx.x, warp=t/32, lane=t%32;
    const int trial=blockIdx.x, model=owner[trial];
    const int N=NX*NH*NZ, Q=NG*ND;
    const long long base=(long long)model*N*Q;
    const R *strike=S+base,*edible=E+base;
    const R *pars=coeff+(long long)model*(2*N+NG+ND+ND*ND+Q+12);
    const R *cost=pars+12,*cap=cost+N,*renewal=cap+N,*seed=renewal+NG,*tr=seed+ND,*growth=tr+ND*ND;
    extern __shared__ R buf[];
    R *p=buf,*aux=buf+N,*stock=buf+2*N,*left=stock+Q,*access=left+Q;
    R *parts=access+Q,*num=parts+8,*factor=num+1;
    for(int i=t;i<N;i+=256) p[i]=initial[(long long)trial*(N+Q)+i];
    for(int j=t;j<Q;j+=256) stock[j]=initial[(long long)trial*(N+Q)+N+j];
    __syncthreads();
    for(int cycle=0;cycle<steps;cycle++){
        const R *supply=inputs+((long long)trial*schedule_stride+offset+cycle)*NG;
        R pop=0;
        for(int i=t;i<N;i+=256)pop+=p[i];
        pop=sum_warp(pop);
        if(lane==0)parts[warp]=pop;
        __syncthreads();
        if(t==0){
            R z=0;
            #pragma unroll
            for(int j=0;j<8;j++)z+=parts[j];
            *num=z;
        }
        __syncthreads();
        const R intercept=(R)1+pars[2]*(*num);
        for(int i=t;i<N;i+=256){
            R food=0;
            #pragma unroll 4
            for(int j=0;j<Q;++j)food+=edible[j*N+i]*stock[j];
            aux[i]=p[i]/(intercept+food/cap[i]);
        }
        __syncthreads();
        for(int j=warp;j<Q;j+=8){
            R h=0;
            #pragma unroll 4
            for(int i=lane;i<N;i+=32)h+=strike[j*N+i]*aux[i];
            h=sum_warp(h);
            if(!lane){
                const R u=stock[j];
                left[j]=u*EXP(-h);
                access[j]=u*(h>0? -EXPM1(-h)/h:(R)1);
            }
        }
        __syncthreads();
        // Each stock is renewed after the simultaneous pressure of all consumers.
        for(int j=t;j<NG;j+=256){
            R tot=0;
            #pragma unroll
            for(int a=0;a<ND;a++)tot+=left[j*ND+a];
            factor[j]=(R)1/((R)1+renewal[j]*tot/supply[j]);
        }
        __syncthreads();
        for(int j=t;j<Q;j+=256){
            int b=j/ND,k=j%ND;
            R amount=0;
            #pragma unroll
            for(int a=0;a<ND;a++)amount+=left[b*ND+a]*growth[b*ND+a]*tr[k*ND+a];
            stock[j]=((R)1-pars[3])*amount*factor[b]+pars[3]*supply[b]*seed[k];
        }
        for(int i=t;i<N;i+=256){
            R food=0;
            #pragma unroll 4
            for(int j=0;j<Q;++j)food+=edible[j*N+i]*access[j];
            R r=p[i],s=aux[i];
            R w=food/cost[i];
            R y=pars[1]==(R)1 ? s*w : (r>0?r*POW(w*(s/r),pars[1]):(R)0);
            aux[i]=pars[0]*r+((R)1-pars[0])*y;
        }
        __syncthreads();
        R *tmp=p;p=aux;aux=tmp;
        #pragma unroll
        for(int a=0;a<3;a++){
            int stride=a==0?NH*NZ:(a==1?NZ:1);
            int width=a==0?NX:(a==1?NH:NZ);
            R coef=pars[4+a];
            for(int it=0;it<(int)pars[7+a];++it){
                for(int i=t;i<N;i+=256){
                    int k=(i/stride)%width;
                    R v=p[i];
                    R lo=k==0?v:p[i-stride];
                    R hi=k==width-1?v:p[i+stride];
                    aux[i]=v+coef*((lo-v)+(hi-v));
                }
                __syncthreads();
                R* swap=p;p=aux;aux=swap;
            }
        }
    }
    for(int i=t;i<N;i+=256)dest[(long long)trial*(N+Q)+i]=p[i];
    for(int j=t;j<Q;j+=256)dest[(long long)trial*(N+Q)+N+j]=stock[j];
}