// Per-instant maximum Gauss-point equivalent stress. SI input, Pa output.
// The comparison uses Saint-Venant torsion plus axial and two bending components.
// No shear due to transverse force, no failure criterion or constitutive damage model.
extern "C" __global__ void section_g(const double* w,const double* phi,double *dst,int n,int m){
    int i=blockIdx.x;
    if(i>=n)return;
    int k=threadIdx.x;
    const double a=w[i*4],b=w[i*4+1],c=w[i*4+2],d=w[i*4+3];
    double best=0.;
    for(int j=k;j<m;j+=blockDim.x){
        const double* v=phi+4*j;
        double ss=a*v[0]+b*v[1]+c*v[2],tt=d*v[3];
        best=fmax(best,ss*ss+3.0*tt*tt);
    }
    __shared__ double s[256];
    s[k]=best;__syncthreads();
    for(int j=128;j>0;j/=2){
        if(k<j)s[k]=fmax(s[k],s[k+j]);
        __syncthreads();
    }
    if(!k)dst[i]=sqrt(s[0]);
}
