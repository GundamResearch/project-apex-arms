// A block covers one minimax section. All scores use IEEE float64.
// 128 rows. Row i spans y=[i-64,i-63]; pixel centers are i-63.5.
#define N 128
#define M 32
#define W 16
__device__ __forceinline__ double sumx(int i){return i*(i+1)*0.5;}
__device__ __forceinline__ double sumq(int i){return i*(i+1)*(2*i+1)*(1./6.);}
__device__ __forceinline__ double sqr(double a){return a*a;}
extern "C" __global__ void design(const double *bounds, const double* radii, const double *area,
   const double* load, int nload, const double *p, int npt,double* scores){
    int i=threadIdx.x, u=blockIdx.x;
    __shared__ double sums[7][N],faces[M*2],x1[N],x2[N],yv[N];
    __shared__ double xc,yc,A,d,ix,iy,ixy,rx,ry,wall;
    __shared__ int bad;
    double *out=scores+u*W;
    if(i<M*2)faces[i]=radii[u*M*2+i];
    if(i==0) {A=area[u];bad=0;wall=1.e8;}
    __syncthreads();
    double lo[2]={-1.e6,-1.e6},hi[2]={1.e6,1.e6};
    #pragma unroll 4
    for(int t=0;t<M;t++){
        double a=bounds[t*2],b=bounds[t*2+1];
        #pragma unroll
        for(int s=0;s<2;s++){
            double cx=(faces[t+s*M]-(i-63.5)*b)/a+63.5;
            if(a<0.)lo[s]=fmax(lo[s],cx);else hi[s]=fmin(hi[s],cx);
        }
        if(i==0)wall=fmin(wall,faces[t]-faces[t+M]);
    }
    int a=(int)ceil(lo[0]),b=(int)floor(hi[0]);
    int l=(int)ceil(lo[1]),r=(int)floor(hi[1]);
    int o=max(0,b-a+1),h=max(0,r-l+1);
    if(o&&(a<1||b>126||i==0||i==127))atomicOr(&bad,1);
    if(h&&(!o||a>l||b<r))atomicOr(&bad,1);
    x1[i]=o?a-0.5:1.e5;x2[i]=o?b+0.5:-1.e5;
    sums[0][i]=o-h;
    sums[1][i]=(o?sumx(b)-sumx(a-1):0.)-(h?sumx(r)-sumx(l-1):0.);
    sums[2][i]=(o-h)*i;
    sums[3][i]=(o?sumq(b)-sumq(a-1):0.)-(h?sumq(r)-sumq(l-1):0.);
    sums[4][i]=(o-h)*i*i;
    sums[5][i]=sums[1][i]*i;
    sums[6][i]=h;
    __syncthreads();
    for(int s=N/2;s;s>>=1){
        if(i<s)for(int k=0;k<7;k++)sums[k][i]+=sums[k][i+s];
        __syncthreads();
    }
    if(i==0){
        double n=sums[0][0];
        if(n<200.||sums[6][0]<16.)bad=1;
        d=sqrt(A/fmax(1.,n));xc=sums[1][0]/n;yc=sums[2][0]/n;
        ix=sums[3][0]-xc*xc*n;iy=sums[4][0]-yc*yc*n;ixy=sums[5][0]-xc*yc*n;
        out[0]=n;out[1]=d;out[2]=xc;out[3]=yc;out[4]=ix;out[5]=iy;out[6]=ixy;
        out[7]=(wall-1.4142135623730951)*d;
    }
    __syncthreads();
    if(bad){
        if(i<16)out[i]=i==7?-1.:999.;
        return;
    }
    sums[0][i]=x2[i];
    sums[1][i]=-x1[i];
    sums[2][i]=o?i+0.5:-200.;
    sums[3][i]=o?0.5-i:-200.;
    sums[4][i]=o?sqr(fmax(fabs(x1[i]-xc),fabs(x2[i]-xc)))+sqr(fabs(i-yc)+.5):0.;
    yv[i]=i-yc;
    __syncthreads();
    for(int s=N/2;s;s>>=1){
        if(i<s)for(int k=0;k<5;k++)sums[k][i]=fmax(sums[k][i],sums[k][i+s]);
        __syncthreads();
    }
    if(i==0){
        out[8]=(sums[0][0]+sums[1][0])*d;out[9]=(sums[2][0]+sums[3][0])*d;
        out[10]=sqrt(sums[4][0])*d;
    }
    __syncthreads();
    double high=-1.e20;
    double den=1.e-6/(d*d*d*(ix*iy-ixy*ixy));
    for(int j=i;j<nload;j+=N){
        double ta=load[3*j+1],tb=load[3*j+2];
        double B=(ix*ta+ixy*tb)*den,C=-(ixy*ta+iy*tb)*den;
        double best=-1.e20;
        #pragma unroll 8
        for(int k=0;k<N;k++){
            if(x1[k]<x2[k])best=fmax(best,yv[k]*B+(C>=0.?x2[k]-0.5-xc:x1[k]+0.5-xc)*C);
        }
        high=fmax(high,load[3*j]*1.e-6/A+best);
    }
    double worst=-1.e15,outside=-1.e15,old=-1.e15,inside=-1.e15;
    for(int j=i;j<npt;j+=N){
        double x=p[3*j]/d+xc,y=p[3*j+1]/d+yc,base=p[3*j+2];
        int row=max(0,min(N-1,(int)floor(y+.5)));
        bool hit=x>=x1[row]&&x<=x2[row]&&fabs(y-row)<=.5;
        double dst=1.e10;
        #pragma unroll 4
        for(int k=0;k<N;k++){
            double dy=fmax(fabs(y-k)-.5,0.);
            double dx=hit?fmax(0.,fmin(x-x1[k],x2[k]-x)):fmax(0.,fmax(x1[k]-x,x-x2[k]));
            dst=fmin(dst,dy*dy+dx*dx);
        }
        double dep=(hit?1.:-1.)*sqrt(dst)*d;
        if(base>.005)worst=fmax(worst,dep);
        if(base>0.)outside=fmax(outside,dep);
        if(base<=0.){old=fmax(old,dep+base);inside=fmax(inside,dep);}
    }
    sums[0][i]=high;sums[1][i]=worst;sums[2][i]=outside;sums[3][i]=old;sums[4][i]=inside;
    __syncthreads();
    for(int z=N/2;z;z>>=1){
        if(i<z)for(int k=0;k<5;k++)sums[k][i]=fmax(sums[k][i],sums[k][i+z]);
        __syncthreads();
    }
    if(i<5)out[11+i]=sums[i][0];
}
