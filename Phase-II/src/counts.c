/* Requires engine.c and draws.h. See counts.py for portable compilation.
   Exact independent Poisson offspring in every phenotype cell, conditional
   on the simultaneous continuum map applied to the current integer census.
*/
static long long poissonize(Source *s,double *x,int n,double k){
    double carry=-log(unif(s));
    long long total=0;
    for(int i=0;i<n;i++){
        double m=k*x[i];
        if(m<0.||!isfinite(m)||m>1.e8)return -1;
        int cells=0;
        // Splitting one unit-rate Poisson process on disjoint intervals of
        // length m produces independent cell counts. Skip the many empty bins.
        if(m<3.){
            carry-=m;
            while(carry<=0.){cells++;carry-=log(unif(s));}
        } else cells=pois(s,m);
        total+=cells;
        x[i]=cells/k;
    }
    return total;
}
API void test_random(uint64_t start,double *out,const double *mean,int n,int count){
    Source s={start,0,0.};
    for(int i=0;i<n;i++){
        double a=0.,b=0.,c=0.,d=0.,e=0.,z=0.;
        for(int j=0;j<count;j++){
            int v=pois(&s,mean[i]);
            a+=v;b+=(v-mean[i])*(v-mean[i]);z+=(v==0);
            double g=gauss(&s);c+=g;d+=g*g;e+=unif(&s);
        }
        double *p=out+i*6;
        p[0]=a/count;p[1]=b/count;p[2]=c/count;p[3]=d/count;p[4]=e/count;p[5]=z/count;
    }
}
API int discrete(const int32_t *shape, const double *v,const double *strike,const double *edible,
 const double *demand,const double *cap,const double *K,const double *growth,
 const double *src,const double *renewal,const double *td,const double *init,const int32_t *times,
 double *stats,double *last,const double *traits,const uint64_t seed,const double scale){
    Source s={seed,0,0.};
    const int n=shape[0]*shape[1]*shape[2],d=shape[3],g=shape[4],T=shape[5],nt=shape[6];
    const int q=d*g,size=n+q;
    int32_t cfg[11];
    memcpy(cfg,shape,11*sizeof(int32_t));
    cfg[5]=1;cfg[6]=0;
    double *buf=(double*)malloc(2*(size_t)size*sizeof(double));
    if(!buf)return -1;
    double *a=buf,*b=a+size;
    memcpy(a,init,size*sizeof(double));
    int dead=sum(a,n)>0?-1:0;
    int pos=0;
    for(int t=0;t<=T;t++){
        if(pos<nt&&times[pos]==t){
            double* row=stats+pos*12;
            double pop=sum(a,n);
            row[0]=pop;
            for(int j=0;j<9;j++)row[j+1]=pop>0?debit(n,a,traits+n*j)/pop:NAN;
            row[10]=dead;row[11]=dead<0?sum(a+n,q):NAN;
            ++pos;
        }
        if(t==T||dead>=0){
            if(dead<0)break;
            if(pos==nt)break;
            continue;
        }
        int code=epoch(cfg,v,strike,edible,demand,cap,K+(size_t)t*g,growth,src,renewal,td,a,NULL,NULL,b);
        if(code){free(buf);return -2;}
        long long count=poissonize(&s,b,n,scale);
        if(count==0)dead=t+1;
        if(count<0){free(buf);return -3;}
        double *temp=a;a=b;b=temp;
    }
    memcpy(last,a,size*sizeof(double));
    free(buf);
    return pos==nt?dead+1:-4;
}
