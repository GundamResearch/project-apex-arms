// Stage II. FP64 throughout. Inputs are the actual 200 Hz GaitSym record and affine joint offsets.
// Each CUDA thread follows one frame through the limb tree. Parents are either the trunk
// or the previous body. Rotations are supplied, so this computes prescribed-motion work,
// not whether the re-targeted anatomy can actively generate those kinematics.
struct Vec {
    double x,y,z;
    __device__ inline Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    __device__ inline Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    __device__ inline Vec operator*(double a)const{return {x*a,y*a,z*a};}
    __device__ inline Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    __device__ inline double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
};
__device__ inline Vec read3(const double* a){return {a[0],a[1],a[2]};}
__device__ inline Vec mv(const double* A,Vec x){
    return {read3(A).dot(x),read3(A+3).dot(x),read3(A+6).dot(x)};
}
extern "C" __global__ void work(const double* frame,const double* model,const double* scales,
        const int* parent,double* energies,int cases,int nt) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;int c=blockIdx.y;
    if(t>=nt || c>=cases)return;
    double L=scales[c*2],invtime=scales[c*2+1];
    Vec rootv={0.,0.,0.},previousv={0.,0.,0.};
    double rootz=0.,prevz=0.;
    #pragma unroll 1
    for(int i=0;i<21;i++){
        const double* f=frame+((i*nt+t)*19);
        const double* m=model+((c*21+i)*13);
        Vec difv={0.,0.,0.}; double difz=0.;
        if(i){
            int pi=parent[i];
            const double* pf=frame+((pi*nt+t)*19);
            Vec ra=mv(pf+7,read3(m+7));
            difv=(pi==0?rootv:previousv)+read3(pf+4).cross(ra);
            difz=(pi==0?rootz:prevz)+ra.z;
        }
        Vec rb=mv(f+7,read3(m+10));
        difv=difv-read3(f+4).cross(rb);
        difz-=rb.z;
        if(i==0){rootv=difv;rootz=difz;}
        previousv=difv;prevz=difz;
        Vec v=(read3(f+1)*L+difv)*invtime;
        double z=L*f[0]+difz;
        Vec w=read3(f+16)*invtime;
        double wr=m[1]*w.x*w.x+m[2]*w.y*w.y+m[3]*w.z*w.z+2.*(m[4]*w.x*w.y+m[5]*w.x*w.z+m[6]*w.y*w.z);
        energies[(c*21+i)*nt+t]=m[0]*(9.81*z+0.5*v.dot(v))+.5*wr;
    }
}
extern "C" __global__ void work_reduce(const double* E,double* sums,int cases,int nt){
    int c=blockIdx.x;int k=threadIdx.x;if(c>=cases)return;
    double together=0.,independent=0.;
    for(int j=k+1;j<nt;j+=blockDim.x){
        double d=0.;
        #pragma unroll
        for(int i=0;i<21;i++){
            const double* a=E+(c*21+i)*nt+j;
            double b=a[0]-a[-1];d+=b;independent+=fmax(0.,b);
        }
        together+=fmax(d,0.);
    }
    __shared__ double t[256],s[256];
    t[k]=together;s[k]=independent;__syncthreads();
    for(int j=128;j>0;j/=2){
        if(k<j){t[k]+=t[k+j];s[k]+=s[k+j];}
        __syncthreads();
    }
    if(!k){sums[c*2]=t[0];sums[c*2+1]=s[0];}
}
// The force-moment cloud consists of exact support vertices of the time samples
// times the boundary pixels. Maximizing a linear functional over their convex hull
// returns exactly the same maximum as a brute-force scan over the raw samples.
extern "C" __global__ void support(const double* vertices,const int* start,const double* x,
                                double* out,int cases,int sections){
    int c=blockIdx.x;int j=blockIdx.y; int k=threadIdx.x;
    if(c>=cases||j>=sections)return;
    Vec a=read3(x+3*(c*sections+j));
    double z=0.;
    for(int i=start[j]+k;i<start[j+1];i+=blockDim.x) z=fmax(z,fabs(read3(vertices+i*3).dot(a)));
    __shared__ double v[256];v[k]=z;__syncthreads();
    for(int i=128;i>0;i/=2){if(k<i)v[k]=fmax(v[k],v[k+i]);__syncthreads();}
    if(!k)out[c*sections+j]=v[0];
}