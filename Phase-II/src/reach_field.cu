// BA. Each lane evaluates an admissible joint pose, then splats its compact
// contact support on a lattice. Positive IEEE-754 floats sort as unsigned words.
#ifndef WIDE
typedef float R;
#define SINF sinf
#define COSF cosf
#define SQRT sqrtf
#else
typedef double R;
#define SINF sin
#define COSF cos
#define SQRT sqrt
#endif
struct Vec{R x,y,z;};
__device__ __forceinline__ Vec operator+(Vec a, Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ __forceinline__ Vec operator-(Vec a, Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ __forceinline__ Vec operator*(Vec a, R s){return {a.x*s,a.y*s,a.z*s};}
__device__ __forceinline__ R dot(Vec a, Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ __forceinline__ Vec cross(Vec a, Vec b){return {a.y*b.z-b.y*a.z,a.z*b.x-b.z*a.x,a.x*b.y-a.y*b.x};}
struct Rot{Vec a;R c,s;
    __device__ Vec apply(Vec b)const{return b*c+cross(a,b)*s+a*((R(1)-c)*dot(a,b));}
};
__device__ __forceinline__ Rot make(Vec a,R v){return {a,COSF(v),SINF(v)};}
__device__ __forceinline__ R sq(R x){return x*x;}
__device__ __forceinline__ R last(R a,R b){return a>b?a:b;}
__device__ __forceinline__ bool ok(Vec a,R rr,const R* __restrict__ faces,int n){
    if(a.y>=-rr) return false;
    // Separating plane test at a sample on a link. The most likely directions
    // have been put first. A failed test does not prove contact.
    for(int i=0;i<n;i++){
        const R *u=faces+4*i;
        if(a.x*u[0]+a.y*u[1]+a.z*u[2]+u[3]>rr) return true;
    }
    return false;
}
extern "C" __global__ void study(const Vec* __restrict__ geometry,const R* __restrict__ angles,
    const R* __restrict__ lengths,const R* __restrict__ faces,const R* __restrict__ spec,
    int nf,int nt, int nl,int nx,int nb,int nz, int savepose, unsigned* __restrict__ res,
    R* __restrict__ poses){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=blockIdx.y;
    if(i>=nt||j>=nl)return;
    const R L=lengths[j];
    Vec O=geometry[0],a=geometry[1],b=geometry[2],c=geometry[3],x=geometry[4],y=geometry[5],z=geometry[6],force=geometry[7];
    const R* A=angles+3*i;
    Rot U=make(x,A[0]),V=make(y,A[1]),W=make(z,A[2]);
    Vec u=U.apply(a),v=U.apply(V.apply(b)),w=U.apply(V.apply(W.apply(c)));
    Vec p=u+v+w,J=O+u*L,K=J+v*L,D=O+p*L;
    Vec cross1=cross(x,p),cross2=cross(U.apply(y),v+w),cross3=cross(U.apply(V.apply(z)),w);
    R aa=dot(cross1,force)*(R(650)/R(360));
    R ab=dot(cross2,force)*(R(650)/R(189));
    R ac=dot(cross3,force)*(R(650)/R(54));
    R gain=R(1)/SQRT(last(R(1),last(sq(aa),last(sq(ab),sq(ac)))));
    const R f=SQRT(L);
    bool clear=ok(O+u*(L*R(.50)),f*R(.062),faces,nf) && ok(J,f*R(.057),faces,nf)
        && ok(J+v*(L*R(.50)),f*R(.047),faces,nf) && ok(K,f*R(.043),faces,nf)
        && ok(K+w*(L*R(.50)),f*R(.044),faces,nf) && ok(D,f*R(.022),faces,nf);
    R X=p.x*L, B=-D.y, Z=-p.z*L;
    if(savepose){
        R* g=poses+4*((long long)j*nt+i);g[0]=X;g[1]=B;g[2]=Z;g[3]=clear?gain:-gain;
    }
    if(!clear||nx==0)return;
    const R x0=spec[0],b0=spec[1],z0=spec[2],dx=spec[3],db=spec[4],dz=spec[5],rx=spec[6],rb=spec[7],rz=spec[8];
    const int x1=max(0,(int)ceil((X-rx-x0)/dx)),x2=min(nx-1,(int)floor((X+rx-x0)/dx));
    const int b1=max(0,(int)ceil((B-rb-b0)/db)),b2=min(nb-1,(int)floor((B+rb-b0)/db));
    const int z1=max(0,(int)ceil((Z-rz-z0)/dz)),z2=min(nz-1,(int)floor((Z+rz-z0)/dz));
    for(int k=z1;k<=z2;k++){
        R d=R(1)-sq((z0+k*dz-Z)/rz);
        for(int q=b1;q<=b2;q++){
            R e=d-sq((b0+q*db-B)/rb);
            if(e<=0)continue;
            unsigned* out=res+(((long long)j*nz+k)*nb+q)*nx;
            for(int r=x1;r<=x2;r++){
                R g=e-sq((x0+r*dx-X)/rx);
                if(g>0)atomicMax(out+r,__float_as_uint((float)(gain*g*g)));
            }
        }
    }
}