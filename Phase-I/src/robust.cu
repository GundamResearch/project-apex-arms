// FP64 upper envelope of F*sqrt(a)/A + bending, before division by a^(3/2).
// Convex in sqrt(a). Eight interpolation intervals supply conservative upper
// bounds, with a direct CPU/GPU cross-check on selected designs.
extern "C" __global__ void boundstress(const double *loads,const int m,const double*points,
 const int*offs,double *table,const double r0,const double step,const double*roots){
    int i=blockIdx.x,j=threadIdx.x;
    int start=offs[i],last=offs[i+1];
    __shared__ double mm[9][128];
    double best[9]={0.,0.,0.,0.,0.,0.,0.,0.,0.};
    for (int k=j;k<m;k+=128) {
        const double f=loads[3*k],t=loads[3*k+1],v=loads[3*k+2];
        double b=-1.e30;
        for(int y=start;y<last;y++)b=fmax(b,t*points[2*y]+v*points[2*y+1]);
        #pragma unroll
        for(int u=0;u<9;u++)best[u]=fmax(best[u],f*(r0+step*u)+b);
    }
    #pragma unroll
    for(int u=0;u<9;u++)mm[u][j]=best[u];
    __syncthreads();
    for (int d=64;d>0;d>>=1) {
        if(j<d){
           #pragma unroll
           for(int u=0;u<9;u++)mm[u][j]=fmax(mm[u][j],mm[u][j+d]);
        }
        __syncthreads();
    }
    if(j<9)table[i*9+j]=mm[j][0];
}