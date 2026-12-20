/* Continuous, finite adult target phenotypes.
   Composition with draws.h is handled by individual.py.
   No dependency on the density integrators. All accumulation in double.
*/
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#ifdef APEX_AVX512
#include <immintrin.h>
#endif
typedef struct { double x,h,z; int a,b,assignment; } Body;
typedef struct { double x,weight; int i; } Pair;
typedef struct {
    int nx,nh,nz,g,d,T,nt,n0,maximum,mode,overlap,record,steps;
    double survival,beta,inter,imm,rho,scale,sd[3],lo[3],hi[3],inv[3];
} Config;
static Config parse_cfg(const int32_t *dims,const double *v){
    Config q;
    q.nx=dims[0];q.nh=dims[1];q.nz=dims[2];q.g=dims[3];q.d=dims[4];
    q.T=dims[5];q.nt=dims[6];q.n0=dims[7];q.maximum=dims[8];
    q.mode=dims[9];q.overlap=dims[10];q.record=dims[11];q.steps=dims[12];
    q.survival=v[0];q.beta=v[1];q.inter=v[2];q.imm=v[3];q.rho=v[4];q.scale=v[5];
    for(int i=0;i<3;++i){
        q.sd[i]=v[6+i];q.lo[i]=v[9+i];q.hi[i]=v[12+i];
        q.inv[i]=(dims[i]-1.)/(q.hi[i]-q.lo[i]);
    }
    return q;
}
static inline double mirror(double x,double lo,double hi) {
    while(x<lo||x>hi){
        if(x<lo)x=lo+(lo-x);
        if(x>hi)x=hi-(x-hi);
    }
    return x;
}
/* Table layout = strike, edible, cost, handling cap, six optional checks. */
static inline void interpolate(const Config *m,const double *tab,const Body *a,int nq,double *r){
    const double input[3]={a->x,a->h,a->z};
    const int sizes[3]={m->nx,m->nh,m->nz};
    int ix[3];double frac[3];
    for(int j=0;j<3;j++){
        double raw=(input[j]-m->lo[j])*m->inv[j];
        if(raw<0.)raw=0.;
        if(raw>sizes[j]-1.)raw=sizes[j]-1.;
        int z=(int)raw;
        if(z==sizes[j]-1)--z;
        ix[j]=z;frac[j]=raw-z;
    }
    const int w=2*nq+8;
    const int j=(ix[0]*m->nh+ix[1])*m->nz+ix[2];
    const double x=frac[0],y=frac[1],z=frac[2];
    const double W[]={ (1-x)*(1-y)*(1-z),(1-x)*(1-y)*z,(1-x)*y*(1-z),(1-x)*y*z,x*(1-y)*(1-z),x*(1-y)*z,x*y*(1-z),x*y*z };
    const int nh=m->nh*m->nz,nz=m->nz;
    const int ids[8]={0,1,nz,nz+1,nh,nh+1,nh+nz,nh+nz+1};
    const double *base=tab+(size_t)w*j;
    int b=0;
#ifdef APEX_AVX512
    for(;b+8<=w;b+=8){
        __m512d s=_mm512_setzero_pd();
        for(int i=0;i<8;++i)s=_mm512_fmadd_pd(_mm512_set1_pd(W[i]),_mm512_loadu_pd(base+(size_t)ids[i]*w+b),s);
        _mm512_storeu_pd(r+b,s);
    }
#endif
    for(;b<w;b++){
        double s=0.;for(int i=0;i<8;++i)s+=W[i]*base[(size_t)ids[i]*w+b];r[b]=s;
    }
}
API void evaluate_bodies(const int32_t *dims,const double *pars,const double *tab,const double *data,double *out){
    Config m=parse_cfg(dims,pars);
    int Q=m.d*m.g;
    for(int i=0;i<m.n0;++i){
        Body a={data[i*3],data[i*3+1],data[i*3+2],-1,-1,-1};
        interpolate(&m,tab,&a,Q,out+(size_t)i*(2*Q+8));
    }
}
static int ascending(const void *a,const void *b){
    const Pair *x=a,*y=b;
    return (x->x>y->x)?1:(x->x<y->x?-1:(x->i-y->i));
}
static inline int choose(const Pair *sel,int n,double word){
    int l=0,r=n-1;
    while(l<r){
        int k=(l+r)/2;
        if(sel[k].weight>word)r=k;else l=k+1;
    }
    return sel[l].i;
}
static double normcdf(double y){return .5*erfc(-.7071067811865475244*y);}
static int draw_generation(const Config *m,Source *rng,int n,Pair *sel,const Body *pop,Body *dest){
    // Selection is a distribution over the parental pool. Both marginals
    // are identical under the Gaussian rank copula, including with assortment.
    if(m->mode==2)qsort(sel,n,sizeof(Pair),ascending);
    double total=0.;
    for(int i=0;i<n;i++){total+=sel[i].weight;sel[i].weight=total;}
    if(!isfinite(total)||total<0.||total>1.e8)return -11;
    int newn=0;
    if(m->overlap){
        for(int i=0;i<n;i++)if(unif(rng)<m->survival){
            dest[newn]=pop[i];dest[newn].a=i;dest[newn].b=-1;dest[newn].assignment=-2;newn++;
        }
    }
    int kids=pois(rng,total);
    if(kids+newn>m->maximum)return -12;
    for(int i=0;i<kids;i++){
        int mom,dad=-1;
        if(m->mode==2){
            double r=gauss(rng),s=gauss(rng);
            mom=choose(sel,n,total*normcdf(r));
            dad=choose(sel,n,total*normcdf(m->rho*r+sqrt(1.-m->rho*m->rho)*s));
        }else{
            mom=choose(sel,n,total*unif(rng));
            if(m->mode)dad=choose(sel,n,total*unif(rng));
        }
        Body a=pop[mom];a.a=mom;a.b=dad;a.assignment=-1;
        if(m->mode==1||m->mode==2){
            a.x=.5*(a.x+pop[dad].x);a.h=.5*(a.h+pop[dad].h);a.z=.5*(a.z+pop[dad].z);
        }
        if(m->mode==3){
            int mask=(int)(next_word(rng)>>61);
            if(mask&1)a.x=pop[dad].x;
            if(mask&2)a.h=pop[dad].h;
            if(mask&4)a.z=pop[dad].z;
            a.assignment=mask;
        }
        a.x=mirror(a.x+m->sd[0]*gauss(rng),m->lo[0],m->hi[0]);
        a.h=mirror(a.h+m->sd[1]*gauss(rng),m->lo[1],m->hi[1]);
        a.z=mirror(a.z+m->sd[2]*gauss(rng),m->lo[2],m->hi[2]);
        dest[newn++]=a;
    }
    return newn;
}
static void describe(const Config *m,const Body *a,int n,const double *R,double *out,int dead){
    out[0]=n;out[13]=dead;
    if(!n){for(int i=1;i<13;i++)out[i]=NAN;return;}
    double x=0.,xx=0.,h=0.,z=0.,small=0.,kg=0.,edge=0.;
    double xmin=1.e8,xmax=-1.e8;
    for(int i=0;i<n;i++){
        x+=a[i].x;xx+=a[i].x*a[i].x;h+=a[i].h;z+=a[i].z;
        small+=(a[i].x<-.6931471805599453094);kg+=exp(a[i].x);
        if(xmin>a[i].x)xmin=a[i].x;
        if(xmax<a[i].x)xmax=a[i].x;
        if(a[i].x<m->lo[0]+.10||a[i].x>m->hi[0]-.10||a[i].h<m->lo[1]+.04||a[i].h>m->hi[1]-.04||a[i].z<m->lo[2]+.025||a[i].z>m->hi[2]-.025)++edge;
    }
    out[1]=x/n;out[2]=sqrt(fmax(0.,xx/n-out[1]*out[1]));out[3]=h/n;out[4]=z/n;out[5]=small/n;out[6]=kg/n;
    out[7]=xmin;out[8]=xmax;out[9]=edge/n;out[10]=0.;out[11]=0.;out[12]=0.;
    for(int j=0;j<m->g*m->d;j++)out[10]+=R[j];
    for(int k=0;k<m->d;k++){
        double u=R[(m->g-1)*m->d+k];out[11]+=u;out[12]+=u*(k+.5)/m->d;
    }
    out[12]/=out[11];
}
static inline double dot(const double *a,const double *b,int n){
    int i=0;double s=0.;
#ifdef APEX_AVX512
    __m512d sum=_mm512_setzero_pd();
    for(;i+8<=n;i+=8)sum=_mm512_fmadd_pd(_mm512_loadu_pd(a+i),_mm512_loadu_pd(b+i),sum);
    s=_mm512_reduce_add_pd(sum);
#endif
    for(;i<n;i++)s+=a[i]*b[i];
    return s;
}
API int lineage(const int32_t *dims,const double *pars,const double *tab,const double *food,
 const double *init,const double *stocks,const double *K,const int32_t *times,
 double *stats,double *last,double *lastR,int32_t *meta,double *record,int32_t *parents,double *snapR,
 double *diag,uint64_t seed){
    Config q=parse_cfg(dims,pars);
    Source rng={seed,0,0.};
    const int nmax=q.maximum,d=q.d,g=q.g,Q=d*g,W=2*Q+8;
    const double *growth=food,*src=food+Q,*renew=src+d,*step=renew+g;
    double *buf=(double*)malloc(((size_t)nmax*(W+1)+5*Q)*sizeof(double));
    Body *bodies=(Body*)malloc(2*(size_t)nmax*sizeof(Body));
    Pair *sel=(Pair*)malloc(nmax*sizeof(Pair));
    if(!buf||!bodies||!sel){free(buf);free(bodies);free(sel);return -20;}
    double *voc=buf,*divisor=voc+(size_t)nmax*W,*R=divisor+nmax,*hz=R+Q,*left=hz+Q,*newR=left+Q,*access=newR+Q;
    Body *adult=bodies,*next=bodies+nmax;
    memcpy(R,stocks,Q*sizeof(double));
    int n=q.n0;
    for(int j=0;j<n;j++){
        Body e={init[3*j],init[3*j+1],init[3*j+2],-1,-1,-1};adult[j]=e;
    }
    int t=0,write=0,at=0,dead=n?-1:0,status=0;
    long long count=0;
    double least=n;
    for(;t<=q.T;t++){
        if(write<q.nt&&times[write]==t){
            describe(&q,adult,n,R,stats+14*write,dead);
            if(q.record){
                if(n>q.steps-at){status=-13;break;}
                for(int j=0;j<n;j++,at++){
                    Body c=adult[j];double *p=record+3*at;
                    p[0]=c.x;p[1]=c.h;p[2]=c.z;
                    int *z=parents+3*at;z[0]=c.a;z[1]=c.b;z[2]=c.assignment;
                }
                memcpy(snapR+write*Q,R,Q*sizeof(double));
            }
            ++write;
        }
        if(t==q.T)break;
        if(n==0)continue;
        const double *supply=K+g*t;
        count+=n;
        const double common=1.+q.inter*n/q.scale;
        memset(hz,0,Q*sizeof(double));
        for(int i=0;i<n;i++){
            double *p=voc+(size_t)i*W;
            interpolate(&q,tab,adult+i,Q,p);
            double amount=dot(p+Q,R,Q);
            double inv=1./(common+amount/p[2*Q+1]);
            divisor[i]=inv;
            for(int j=0;j<Q;j++)hz[j]+=p[j]*(inv/q.scale);
        }
        for(int j=0;j<Q;j++){
            left[j]=R[j]*exp(-hz[j]);
            access[j]=R[j]*(hz[j]>0?-expm1(-hz[j])/hz[j]:1.);
        }
        for(int i=0;i<n;i++){
            const double *p=voc+(size_t)i*W;
            double intake=divisor[i]*dot(p+Q,access,Q);
            double rel=intake/p[2*Q];
            double a=(1.-q.survival)*(q.beta==1.?rel:pow(rel,q.beta));
            sel[i].weight=a+(q.overlap?0.:q.survival);
            sel[i].x=adult[i].x;sel[i].i=i;
            if(t==0)diag[i]=sel[i].weight;
        }
        for(int j=0;j<g;j++){
            double total=0.;int off=j*d;
            for(int k=0;k<d;k++)total+=left[off+k];
            double factor=1./(1.+renew[j]*total/supply[j]);
            for(int k=0;k<d;k++)left[off+k]*=factor*growth[off+k];
            for(int k=0;k<d;k++){
                double y=dot(left+off,step+d*k,d);
                newR[off+k]=(1.-q.imm)*y+q.imm*supply[j]*src[k];
            }
        }
        int born=draw_generation(&q,&rng,n,sel,adult,next);
        if(born<0){status=born;break;}
        n=born;if(!n)dead=t+1;
        if(least>n)least=n;
        Body *tmp=adult;adult=next;next=tmp;
        double *stock=R;R=newR;newR=stock;
    }
    if(!status){
        for(int j=0;j<n;j++){last[3*j]=adult[j].x;last[3*j+1]=adult[j].h;last[3*j+2]=adult[j].z;}
        memcpy(lastR,R,Q*sizeof(double));
        meta[0]=n;meta[1]=dead;meta[2]=at;meta[3]=(int)least;meta[4]=write;
        diag[nmax]=(double)count;
    }
    free(buf);free(bodies);free(sel);
    return status;
}
