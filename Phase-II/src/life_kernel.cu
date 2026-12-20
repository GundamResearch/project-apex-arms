/* BL3. Mathematical reproduction schedules from published annual factors.
 * Discrete maximum of a Weibull shape and integral ages. Double throughout.
 */
typedef double Real;
__device__ __forceinline__ Real at(Real a, int x, int end,Real f) {
  if(a==0.) return 1.-(1.-f)*(Real)x/end;
  if(a>0.) return f+(1.-f)*expm1(a*((Real)x/end-1.))/expm1(-a);
  return f+(1.-f)*exp(a*(Real)x/end)*expm1(a*(1.-(Real)x/end))/expm1(a);
}
__device__ __forceinline__ Real value(Real a, int s,int n,Real f,const Real *b) {
    // Sum geometric progression. Use the stable direct function if nearly flat.
    Real t=0.;
    if(fabs(a)<.001) {
        for(int i=s;i<=n;i++) t+=b[i]*at(a,i,n,f);
    } else if (a<0.) {
        Real ratio=exp(a/n),r=exp(a*s/n);
        Real den=(1.-f)/(-expm1(a));
        Real sub=(f-exp(a))/(-expm1(a));
        for(int i=s;i<=n;i++){t+=(sub+den*r)*b[i];r*=ratio;}
    }else{
        Real ratio=exp(-a/n),r=1.;
        Real den=(1.-f)/(-expm1(-a));
        for(int i=n;i>=s;i--){t+=(f+den*(1.-r))*b[i];r*=ratio;}
    }
    return t;
}
extern "C" __global__ void draw(const Real *x,Real *out,int n,int which,int fcase,Real floor,Real scale, int legacy,int N){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if (i>=N)return;
 const Real *u=x+9LL*i; Real *o=out+10LL*i;
 int a=(which==2)?(int)u[5]:which;
 int k=(fcase==4)?(int)u[6]:fcase;
 Real amount=(a==0?u[7]:u[8]);
 int s=(int)u[1];
 int gap=n-s;
 Real b[49],hi=0.,beta=.30*gap;
 for(int j=s;j<=n;++j){
    Real age=(j-s);
    Real q=1.;
    if(k==1) q=-expm1(log(.001/amount)*age/gap);
    if(k==2) q=1.-age/gap;
    if(k==3) q=(age/beta)*exp(-(age/beta)*(age/beta));
    b[j]=q;hi=fmax(q,hi);
 }
 Real B=0.;
 for(int j=s;j<=n;++j){
    b[j]*=scale*amount/hi;
    if(k==1)b[j]*=hi;
    B+=b[j];
 }
 Real low=floor*B;
 int feasible=(low<1.&&B-(1.-floor)*b[n]>1.);
 o[0]=feasible; o[1]=low;
 if(!feasible && !legacy){for(int l=2;l<10;++l)o[l]=0.;return;}
 Real l=legacy?-999.:-400., h=legacy?1000.:400.;
 for(int z=0;z<(legacy?15:56);++z){
    Real mid=0.5*(l+h);
    Real y=value(mid,s,n,floor,b);
    if(y<1.)l=mid;else h=mid;
 }
 Real shape=.5*(l+h);
 Real rate=0.,t=0.,kg=0.,alive=0.;
 for(int j=s;j<=n;++j){
    Real y=at(shape,j,n,floor);
    rate+=y*b[j];t+=y*b[j]*j;
    alive+=y;
    kg+=y*(5.+u[0]/(1.+exp(-.55*(j-16.2))));
 }
 kg/=alive;
 Real g=t/rate;
 Real rho=pow(10.,u[2])*pow(kg*1000.,-.75);
 Real per_area=rho*u[4]/(legacy?t:g);
 o[2]=shape; o[3]=rate; o[4]=t; o[5]=g; o[6]=kg; o[7]=rho;
 o[8]=per_area; o[9]=per_area*u[3];
}
