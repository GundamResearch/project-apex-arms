// Reduce a population against strictly increasing scalarizations, using one block per criterion.
// Each retained maximizer is a supported point. The augmented max-min cases include non-convex fronts.
extern "C" __global__ void lead(const float* Z,const float* W,int* idx,int n,int dim) {
    int d=blockIdx.x;
    int k=threadIdx.x;
    float best=-1.e20f;
    int chosen=-1;
    for(int i=k;i<n;i+=blockDim.x){
        float sum=0.f, worst=1.e20f;
        #pragma unroll
        for(int j=0;j<6;j++){
            float z=Z[j*n+i];
            float w=W[d*dim+j];
            sum+=z*w;
            worst=fminf(worst,(z-0.70f)*w);
        }
        float merit=d%3==0?sum:worst+.035f*sum;
        if(merit>best || (merit==best && i<chosen)){best=merit;chosen=i;}
    }
    __shared__ float value[256];
    __shared__ int arg[256];
    value[k]=best;arg[k]=chosen;
    __syncthreads();
    for(int j=128;j>0;j/=2){
        if(k<j){
            float val=value[k+j];
            int p=arg[k+j];
            if(val>value[k] || (val==value[k]&&p<arg[k])){
                value[k]=val;arg[k]=p;
            }
        }
        __syncthreads();
    }
    if(k==0) idx[d]=arg[0];
}