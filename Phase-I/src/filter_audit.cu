// Each thread computes the extreme signed normal stress magnitude on one
// time slice. B is indexed by in-plane angle, hull vertex, Fz/Mx/My.
// One maximum is returned per block, retaining the earliest maximizing time.
extern "C" __global__ void sweep(const double* __restrict__ f,
 const double* __restrict__ b, int n, int hull, int chunks,
 double *maxima, int *indices) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x, a=blockIdx.y;
    __shared__ double local[256]; __shared__ int stamp[256];
    double m=-1.0;
    if (t<n) {
        const double z=f[3*t],x=f[3*t+1],y=f[3*t+2];
        const double* u=b+3*a*hull;
        for(int i=0;i<hull;i++)m=fmax(m,fabs(z*u[3*i]+x*u[3*i+1]+y*u[3*i+2]));
    }
    int k=threadIdx.x;local[k]=m;stamp[k]=t;
    __syncthreads();
    for(int d=128;d;d>>=1) {
        if(k<d && (local[k+d]>local[k] || (local[k+d]==local[k] && stamp[k+d]<stamp[k]))){
            local[k]=local[k+d];stamp[k]=stamp[k+d];
        }
        __syncthreads();
    }
    if(!k){maxima[a*chunks+blockIdx.x]=local[0];indices[a*chunks+blockIdx.x]=stamp[0];}
}