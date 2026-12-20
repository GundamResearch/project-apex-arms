// One row per 2.5 mm material patch. Each row stores seven coefficients, followed by padding.
extern "C" __global__ void gauge_g(const double *w,const double *phi,double *dst,int n,int m){
 int i=blockIdx.x;if(i>=n)return;
 int r=threadIdx.x;
 double a=w[4*i],b=w[4*i+1],c=w[4*i+2],d=w[4*i+3];
 double best=0;
 for(int j=r;j<m;j+=256){
  const double* u=phi+8*j;
  double z=u[0]*(a*a)+u[1]*(b*b)+u[2]*(c*c)+u[3]*(a*b)+u[4]*(a*c)+u[5]*(b*c)+u[6]*(d*d);
  best=fmax(best,z);
 }
 __shared__ double mx[256];
 mx[r]=best;__syncthreads();
 for(int j=128;j>0;j>>=1){if(r<j)mx[r]=fmax(mx[r],mx[r+j]);__syncthreads();}
 if(!r)dst[i]=sqrt(mx[0]);
}