// BF. One block per target, nested admissible joint ranges.
// The compact continuous-link test is in scaled ellipsoid coordinates.
#ifdef DOUBLE
 typedef double Real;
 #define V double4
 #define ROOT sqrt
#else
 typedef float Real;
 #define V float4
 #define ROOT sqrtf
#endif
#define NUM(x) Real(x)
#define DEV __device__ __forceinline__
struct P {Real x,y,z;};
DEV P transform(V pos, V site,Real ax,Real az){
 return {(pos.x-site.x)*ax,pos.y,(pos.z-site.z)*az};
}
DEV P diff(P a,P b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
DEV Real d(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
DEV Real square(Real x){return x*x;}
DEV bool blocked(P a,P b,Real limit,Real end){
 P v=diff(b,a);
 Real k=-d(a,v)/d(v,v);
 k=k<NUM(0)?NUM(0):(k>end?end:k);
 P z={a.x+k*v.x,a.y+k*v.y,a.z+k*v.z};
 return d(z,z)<square(limit);
}
extern "C" __global__ void witness(
 const V * __restrict__ body,const V* __restrict__ elbow,const V* __restrict__ wrist,
 const V* __restrict__ finger,const int* __restrict__ tier,int n,
 const V* __restrict__ sites,Real ax,Real az,Real rootL,Real invmin,
 int* __restrict__ results){
 const int k=threadIdx.x,ix=blockIdx.x;
 __shared__ unsigned long long best[17];
 if(k<17)best[k]=0;
 __syncthreads();
 V S=sites[ix];
 P O=transform(body[0],S,ax,az);
 const Real b=S.y,tol=S.w;
 const Real ext=tol*invmin;
 const Real hi=square(b+ext),lo=b>ext?square(b-ext):NUM(0);
 Real u=rootL*invmin;
 Real l0=b+NUM(.062)*u,l1=b+NUM(.047)*u,l2=b+NUM(.044)*u;
 if(d(O,O)>=square(l0)){
  for(int i=k;i<n;i+=blockDim.x){
    V pos=finger[i];
    P v=transform(pos,S,ax,az);
    Real rr=d(v,v);
    if(rr>hi||rr<lo)continue;
    P nrm={v.x*ax,v.y,v.z*az};
    Real nn=d(nrm,nrm);
    if(square(v.y)<NUM(.16)*nn)continue;
    P dif={pos.x-S.x,pos.y,pos.z-S.z};
    Real delta=(1-b/ROOT(rr))/tol;
    Real weight=1-delta*delta*d(dif,dif);
    if(weight<=0)continue;
    unsigned z=__float_as_uint((float)(pos.w*weight*weight));
    int group=tier[i];
    
    
    V W=wrist[i];
    P tip={pos.x-W.x,pos.y-W.y,pos.z-W.z};
    Real p=d(nrm,tip);
    if(p>0&&p*p>NUM(.04)*nn*d(tip,tip))continue;
    P J=transform(elbow[i],S,ax,az),K=transform(W,S,ax,az);
    if(blocked(K,v,l2,NUM(.55))||blocked(J,K,l1,NUM(1))||blocked(O,J,l0,NUM(1)))continue;
    atomicMax(best+group,((unsigned long long)z<<32)|((unsigned)(~i)));
  }
 }
 __syncthreads();
 if(k==0){
   unsigned long long high=0;
   for(int j=0;j<17;++j){
      unsigned long long x=best[j];if(x>high)high=x;
      results[ix*17+j]=high? ~((int)high):-1;
   }
 }
}