// FP64. A block visits all nodes for one instant. Ties use the smaller index.
extern "C" __global__ void field29(const double* __restrict__ w,
                const double* __restrict__ phi, double* value,int* where,int n,int m){
    const int row=blockIdx.x, id=threadIdx.x;
    if(row>=n)return;
    const double a=w[6*row],b=w[6*row+1],c=w[6*row+2],d=w[6*row+3];
    const double e=w[6*row+4],f=w[6*row+5];
    int bestidx=2147483647; double hi=-1.;
    for(int j=id;j<m;j+=blockDim.x){
        double q=a*(a*phi[j+0*m]+b*phi[j+1*m]+c*phi[j+2*m]+d*phi[j+3*m]+e*phi[j+4*m]+f*phi[j+5*m])
             +b*(b*phi[j+6*m]+c*phi[j+7*m]+d*phi[j+8*m]+e*phi[j+9*m]+f*phi[j+10*m])
             +c*(c*phi[j+11*m]+d*phi[j+12*m]+e*phi[j+13*m]+f*phi[j+14*m])
             +d*(d*phi[j+15*m]+e*phi[j+16*m]+f*phi[j+17*m])
             +e*(e*phi[j+18*m]+f*phi[j+19*m])
             +f*(f*phi[j+20*m]);
        if(q>hi){hi=q;bestidx=j;}
    }
    for(int k=16;k>0;k>>=1){
        double q=__shfl_down_sync(0xffffffff,hi,k);
        int ix=__shfl_down_sync(0xffffffff,bestidx,k);
        if(q>hi || (q==hi && ix<bestidx)){hi=q;bestidx=ix;}
    }
    __shared__ double tmp[32];__shared__ int ip[32];
    if(!(id%32)){tmp[id/32]=hi;ip[id/32]=bestidx;}
    __syncthreads();
    if(id<32){
        hi=(id<(int)blockDim.x/32)?tmp[id]:-1.;
        bestidx=(id<(int)blockDim.x/32)?ip[id]:2147483647;
        for(int k=16;k>0;k>>=1){
            double q=__shfl_down_sync(0xffffffff,hi,k);
            int ix=__shfl_down_sync(0xffffffff,bestidx,k);
            if(q>hi || (q==hi && ix<bestidx)){hi=q;bestidx=ix;}
        }
        if(!id){value[row]=sqrt(hi);where[row]=bestidx;}
    }
}
