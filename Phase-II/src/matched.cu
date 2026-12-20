// Additional kernel compiled with object.cu. Coded maxima retain exact pose order on ties.
typedef unsigned long long U64;
extern "C" __global__ void paired(
 const V * __restrict__ body,const V* __restrict__ elbow,const V* __restrict__ wrist,
 const V* __restrict__ finger,int n,const V* __restrict__ sites,
 Real ax,Real az,Real rootL,Real invmin,const V* __restrict__ ref,
 U64* __restrict__ results){
 const int k=threadIdx.x,ix=blockIdx.x;
 __shared__ U64 best[4];
 if(k<4)best[k]=0;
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
    V W=wrist[i];
    P tip={pos.x-W.x,pos.y-W.y,pos.z-W.z};
    Real p=d(nrm,tip);
    if(p>0&&p*p>NUM(.04)*nn*d(tip,tip))continue;
    P J=transform(elbow[i],S,ax,az),K=transform(W,S,ax,az);
    if(blocked(K,v,l2,NUM(.55))||blocked(J,K,l1,NUM(1))||blocked(O,J,l0,NUM(1)))continue;
    U64 id=(unsigned)(~i);
    float score=(float)(pos.w*weight*weight);
    U64 z=((U64)__float_as_uint(score)<<32)|id;
    atomicMax(best,z);
    V B=ref[ix];
    if(B.w>0){
       Real dd=square((pos.x-B.x)/NUM(.16))+square((pos.y-B.y)/NUM(.115))+square((pos.z-B.z)/NUM(.15));
       if(dd<NUM(4))atomicMax(best+3,z);
       if(dd<NUM(1)){
          atomicMax(best+1,z);
          unsigned zs=__float_as_uint((float)(score*square(NUM(1)-dd)));
          atomicMax(best+2,((U64)zs<<32)|id);
       }
    }
  }
 }
 __syncthreads();
 if(k<4)results[4*ix+k]=best[k];
}