/* AY. Tracked first passage with a Markov change of measure, after draws.h.
   k=0 is a background population. The tracked family has types 1..J-1. */
#include <string.h>
#ifdef _WIN32
#define EXPORT_AP __declspec(dllexport)
#else
#define EXPORT_AP __attribute__((visibility("default")))
#endif
#define LEN 132
static int marked_draw(Source *rng, int last, const double *means, const double *u,
                       double intensity, int weighted, double *count){
    if(weighted && !(intensity>0.))return -3;
    double first=weighted?-log1p(unif(rng)*expm1(-intensity)):0.;
    double total=0.;int need=weighted;
    for(int j=1;j<=last;j++){
        double b=means[j];if(!(b>=0.)||b>1.e8)return -4;
        if(!need){count[j]=pois(rng,b);continue;}
        double q=b*u[j];
        if(q>0. && total+q>=first){
            double distance=fmax(0.,fmin(q,first-total));
            count[j]=1.+pois(rng,fmax(0.,b-distance));
            need=0;
        }else{
            count[j]=pois(rng,b*(1.-u[j]));
        }
        total+=q;
    }
    return need?-5:0;
}
EXPORT_AP int test_transition(int k,int n,uint64_t seed,const double *means,const double *u,double *dst){
    double h=0.;Source rng={seed,0,0.};
    for(int i=1;i<=k;i++)h+=means[i]*u[i];
    for(int i=0;i<n;i++){
        int code=marked_draw(&rng,k,means,u,h,1,dst+(size_t)i*(k+1));
        if(code<0)return code;
    }
    return 0;
}
static double dot16(const double *x,const double *y){
    double v=0.;
    for(int k=0;k<16;k++)v+=x[k]*y[k];
    return v;
}
static int family(int J,int K,int cap,int steps,int weighted,uint64_t seed,
              const double *par,const double *tab,const double *init,const double *rates,
              const double *mu,const double *u,double *out,double *snap,int every){
    if(J>=LEN||J<2||K<0||steps<1||par[1]!=1.)return -1;
    const double survival=par[0],interference=par[2],imm=par[3];
    const double *capacity=par+4,*renew=par+6,*growth=par+8,*source=par+24,*T=par+32;
    Source rng={seed,0,0.};
    double stock[16],hz[16],left[16],pay[16],n[LEN]={0},b[LEN],inv[LEN],ell[LEN]={0};
    double tracked=1.,peak=1.,logw=0.,largest=0.,work=0.,maxn=0.,minr=1.e20;
    int when=0,finish=0,reason=0,edge=1;
    if(K>0){n[0]=round(init[0]*K);memcpy(stock,init+1,16*sizeof(double));}
    n[1]=1.;
    for(int i=1;i<J;i++)ell[i]=-log1p(-u[i]);
    if(every>0)memcpy(snap,n,(1+J)*sizeof(double));
    for(int t=0;t<steps;t++){
        if(tracked>=cap){reason=2;break;}
        if(tracked<=0.){reason=3;break;}
        if(tracked>peak){peak=tracked;when=t;}
        double level=0.;
        memset(b,0,(J+1)*sizeof(double));
        if(K>0){
            double den=1.+interference*(tracked+n[0])/K;
            if(n[0]<minr)minr=n[0];
            memset(hz,0,sizeof(hz));
            for(int i=0;i<=edge;i++)if(n[i]>0.){
                const double *a=tab+(size_t)i*34;
                inv[i]=1./(den+dot16(a+16,stock)/a[33]);
                double effort=(n[i]/K)*inv[i];
                for(int j=0;j<16;j++)hz[j]+=effort*a[j];
            }
            for(int j=0;j<16;j++){
                double removed=-expm1(-hz[j]);
                left[j]=stock[j]*(1.-removed);
                pay[j]=stock[j]*(hz[j]>0.?removed/hz[j]:1.);
            }
        }
        for(int i=K==0?1:0;i<=edge;i++)if(n[i]>0.){
            work+=1.;
            const double *a=tab+(size_t)i*34;
            double mean=n[i]*(K==0?rates[i]:survival+(1.-survival)*dot16(a+16,pay)*inv[i]/a[32]);
            if(i==0){b[0]=mean;continue;}
            double d=.5*mu[i]*mean;
            b[i]+=mean*(1.-mu[i]);b[i+1]+=d;b[i-1]+=d;
            level+=n[i]*ell[i];
        }
        int last=edge+1;
        double intensity=0.;
        for(int i=1;i<=last;i++)intensity+=b[i]*u[i];
        if(weighted){
            double ph=-expm1(-intensity),h=-expm1(-level);
            if(!(ph>0. && h>0.))return -2;
            double change=log(ph/h);
            largest=fmax(largest,fabs(change));logw+=change;
        }
        if(K>0){
            if(!(b[0]>=0.)||b[0]>1.e8)return -7;
            n[0]=pois(&rng,b[0]);
            for(int p=0;p<2;p++){
                double sum=0.;
                for(int i=0;i<8;i++)sum+=left[p*8+i];
                double d=(1.-imm)/(1.+renew[p]*sum/capacity[p]);
                for(int j=0;j<8;j++){
                    double r=0.;
                    for(int i=0;i<8;i++)r+=growth[p*8+i]*left[p*8+i]*T[i*8+j];
                    stock[p*8+j]=d*r+imm*capacity[p]*source[j];
                }
            }
        }
        int code=marked_draw(&rng,last,b,u,intensity,weighted,n);
        if(code<0)return code;
        finish=t+1;
        tracked=0.;edge=0;
        for(int i=1;i<=last && i<J;i++)if(n[i]>0.){edge=i;tracked+=n[i];}
        if(every>0 && finish%every==0)memcpy(snap+(size_t)(finish/every)*(1+J),n,(1+J)*sizeof(double));
        maxn=fmax(maxn,tracked);
        if(n[J]>0.){reason=1;break;}
        if(tracked>=cap){reason=2;break;}
        if(tracked<=0.){reason=3;break;}
    }
    out[0]=reason;out[1]=finish;out[2]=peak;out[3]=when;out[4]=work;out[5]=logw;out[6]=largest;out[7]=tracked;
    out[8]=n[0];out[9]=K?minr:0.;out[10]=n[J];out[11]=maxn;
    return 0;
}
EXPORT_AP int many_families(const int *dim,const uint64_t *seeds,
    const double *par,const double *tab,const double *init,const double *rates,const double *mu,const double *u,double *out,double *snap){
    for(int i=0;i<dim[5];i++){
        int code=family(dim[0],dim[1],dim[2],dim[3],dim[4],seeds[i],par,tab,init,rates,mu,u,out+12*i,snap,dim[6]);
        if(code<0)return code;
    }
    return 0;
}