/* Continuous analytic mechanics, same 25 input regions as mechanics.py.
   All zeroth, first and second moments evaluated from quadratics in
   (1, axial, transverse, distal stretch) grouped by shared transforms. */
static inline double quadratic(const double *q,double a,double b,double d){
    return q[0]+a*(q[1]+q[4]*a+q[5]*b+q[6]*d)+b*(q[2]+q[7]*b+q[8]*d)+d*(q[3]+q[9]*d);
}
static inline double linear3(const double *q,double a,double b,double d){
    return q[0]+a*q[1]+b*q[2]+d*q[3];
}
static inline void interpolate(const Config *m,const double *tab,const Body *a,int nq,double *r){
    const double x=a->x,h=a->h,z=a->z;
    const double scale=exp(x/3.),M=exp(x),t=exp(h),d=exp(z+tab[0]*x),l=tab[1];
    const double lost=(t*t-1.)*tab[2]+(t-1.)*tab[3];
    const double w=1.-lost*tab[4],wb=w-lost*tab[5],normal=sqrt(w);
    const double mass[]={t*t,t,wb,w,w,w};
    const double axial[]={1.,1.,1.,l,1.,d};
    const double normal_scales[]={t,sqrt(t),sqrt(wb),sqrt(w/l),normal,sqrt(w/d)};
    double mx=0.,my=0.,yaw=0.,swing=0.;
    for(int k=0;k<6;k++){
        const double *row=tab+36+28*k;
        double u=axial[k],v=normal_scales[k],wt=mass[k];
        mx+=wt*linear3(row,u,v,d);my+=wt*linear3(row+4,u,v,d);
        yaw+=wt*quadratic(row+8,u,v,d);
        if(k>=4)swing+=wt*quadratic(row+18,u,v,d);
    }
    yaw-=(mx*mx+my*my)/tab[6];
    const double hip=1.-(d-1.)*tab[7],support=mx*scale/(tab[6]*tab[8]*w);
    const double turn=w*tab[9]/(scale*scale*yaw);
    const double accel=w/(scale*hip);
    const double leg_motion=swing/(tab[10]*hip*hip);
    const double stress=scale*d*d*sqrt(d)/(w*normal);
    const double U=tab[11]*(.7*tab[12]*log(turn)+.3*log(accel))-tab[13];
    const double V=tab[14]*x+tab[15]*h-tab[16];
    const double search=tab[17]*exp(tab[18]*x)*pow(hip,.35);
    const double cost_move=pow(hip*scale,-.77);
    const double over=fmax(stress-1.,0.),hot=fmax(scale-1.,0.);
    r[2*nq]=((1.-tab[19])*exp(x*tab[20])+tab[19]*M*cost_move*(.85+.15*leg_motion))
        *(1.+tab[21]*(support*support-1.)+tab[22]*over*over)*(1.+tab[23]*hot*hot);
    r[2*nq+1]=tab[24]*exp(.9*x);
    r[2*nq+2]=tab[25]*(scale*scale*t*t);r[2*nq+3]=turn;
    r[2*nq+4]=stress;r[2*nq+5]=support;r[2*nq+6]=tab[26]*cost_move;r[2*nq+7]=scale*hip*tab[27];
    const double *u0=tab+36+168,*v0=u0+nq,*size=v0+nq;
    const double u=exp(-U),v=exp(-V),com=exp(-x*tab[28]);
    for(int i=0;i<m->g;i++){
        const double gain=pow(1.+com*size[i],-1./tab[28]);
        int j=i*m->d,end=j+m->d;
#ifdef APEX_AVX512
        for(;j+8<=end;j+=8){
            __m512d one=_mm512_set1_pd(1.);
            __m512d pu=_mm512_fmadd_pd(_mm512_loadu_pd(u0+j),_mm512_set1_pd(u),one);
            __m512d pv=_mm512_fmadd_pd(_mm512_loadu_pd(v0+j),_mm512_set1_pd(v),one);
            __m512d total=_mm512_div_pd(_mm512_set1_pd(search),_mm512_mul_pd(pu,pv));
            _mm512_storeu_pd(r+j,total);
            _mm512_storeu_pd(r+nq+j,_mm512_mul_pd(total,_mm512_set1_pd(gain)));
        }
#endif
        for(;j<end;j++){
            r[j]=search/((1.+u0[j]*u)*(1.+v0[j]*v));
            r[nq+j]=r[j]*gain;
        }
    }
}