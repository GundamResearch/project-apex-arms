// A lane = one (design, matched environmental draw). SI units throughout.
// Inputs are immutable. No cross-lane reduction and no random sampling on device.
extern "C" __global__ void task_floor(const double* geom, const double* pars,
    const double* f0, const double* reference, double* result,
    const int ns, const int nd) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=ns*nd) return;
    int ai=i/ns, si=i%ns;
    const double *p=pars+si*13,*j=geom+ai*12,*b=reference+si*18;
    const double h=j[0],d=j[1],lev=j[10];
    double a[8],l[8],force[8];
    const double lnscale = pow(h,p[11])*pow(d,1.-p[11])*p[7];
    const double rscale = lev*(h*p[10]+d*(1.-p[10]));
    const double surplus = fmax(0.,j[6]*p[2]*p[3]-j[5]*p[12]);
    const double ft=j[8]*p[6],sk=j[7]*p[5];
    double lo=1.e80,m5=0.;
    for(int arch=0;arch<3;arch++) {
        #pragma unroll
        for(int u=0;u<8;u++) {
            const double* r=f0+4*u;
            const double dL=sqrt(h*h*(1.-r[3]*r[3])+d*d*r[3]*r[3]);
            l[u]=r[1]*(arch==0?lnscale:arch==1?dL*p[7]:p[7]);
            a[u]=r[2]*(arch==0?rscale:arch==1?h*d*lev/dL:lev);
            force[u]=2.*a[u]*r[0]*j[4]*(r[1]/l[u])*p[2]*p[4];
        }
        for(int task=0;task<3;task++) {
            const double distance = task==0?j[9]:task==1?.95:4.75-j[3];
            const double angle=2.*asin(.5*p[0]/distance);
            const double omega=1./(distance*cos(.5*angle));
            const double cap=fmin(ft,fmin(sk/distance,surplus/((1.30*j[2]+distance)*p[1])));
            double stat=0.,dyn=0.,strain=0.;
            #pragma unroll
            for(int u=0;u<8;u++){
                const double dist=a[u]*angle/l[u];
                const double err=dist-p[8], v=a[u]*omega/(10.*l[u]);
                const double impulse=force[u]*fmax(0.,1.-p[9]*err*err);
                strain=fmax(strain,dist);
                stat+=impulse;
                dyn+=impulse*fmax(0.,(1.-v)/(1.+4.*v));
            }
            const int ix=task*6+arch*2;
            double x=strain<=.36?fmin(stat/distance,cap)/b[ix]:0.;
            double y=strain<=.36?fmin(dyn/distance,cap)/b[ix+1]:0.;
            lo=fmin(lo,fmin(x,y));
            if(ix==0)m5=x;
        }
    }
    result[i]=lo;
    result[ns*nd+i]=m5;
}