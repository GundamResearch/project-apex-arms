// Each load and vertex supplies two signed stress functions. All quantities are FP64.
// Maximize the numerators on t=tan(theta/2). The denominator is shared and positive.
extern "C" __global__ void expand(const double *X,const double *K,double *P,int n,int points){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const double *u=X+3*((i/2)/points), *v=K+3*((i/2)%points);
    double sign=(i&1)?-1.:1.;
    double f=u[0]*v[0],a=u[1]*v[1]+u[2]*v[2],b=u[1]*v[2]-u[2]*v[1];
    P[3*i]=sign*(f+a);
    P[3*i+1]=sign*(2.*b);
    P[3*i+2]=sign*(f-a);
}
extern "C" __global__ void winners(const double *P,const double *knots,int *mx,int n){
    int j=blockIdx.y,tid=threadIdx.x;
    double v=.5*(knots[j]+knots[j+1]);
    int ind=-1;double score=-1.e300;
    for(int i=blockIdx.x*blockDim.x+tid;i<n;i+=gridDim.x*blockDim.x){
        double q=P[3*i]+v*(P[3*i+1]+v*P[3*i+2]);
        if(q>score){score=q;ind=i;}
    }
    __shared__ double a[256]; __shared__ int b[256];
    a[tid]=score;b[tid]=ind;__syncthreads();
    for(int h=128;h;h>>=1){
       if(tid<h && (a[tid+h]>a[tid]||(a[tid+h]==a[tid]&&b[tid+h]<b[tid]))){
          a[tid]=a[tid+h];b[tid]=b[tid+h];
       }
       __syncthreads();
    }
    if(!tid)mx[j*gridDim.x+blockIdx.x]=b[0];
}
extern "C" __global__ void prune(const double *P,const double *knots,const double *ref,
                                  int n,int nr,double margin,unsigned char *retain){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const double c0=P[3*i],c1=P[3*i+1],c2=P[3*i+2];
    for(int j=0;j<nr;j++){
        double a=c0-ref[3*j],b=c1-ref[3*j+1],c=c2-ref[3*j+2];
        double x=knots[j],y=knots[j+1];
        // Exact degree-2 Bernstein coefficients of the difference on [x,y].
        if(a+x*(b+c*x)>=-margin||a+.5*b*(x+y)+c*x*y>=-margin||a+y*(b+c*y)>=-margin){
           retain[i]=1;return;
        }
    }
    retain[i]=0;
}