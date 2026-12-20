/* Overlapping, age-structured quantitative model. No calendar-time inference.
   Reuse common representation, interpolation and sampling, not the demography.
   The input body is an individual's adult target. Life-stage foraging tables
   use its current mass fraction. Array order always follows the Python wrapper.
*/
#define AGEWIDTH (OBSWIDTH+8)
static void age_description(const Config *q,int n,int L,int stages,const Body *p,
    const int32_t *age,const double *coeff,const double *history,const double *stock,
    int dead,double *out){
    describe_quantitative(q,p,coeff,L,n,stock,dead,out);
    for(int j=OBSWIDTH;j<AGEWIDTH;j++)out[j]=0.;
    for(int j=0;j<stages;j++)out[AGEWIDTH+j]=0.;
    if(!n){
        out[24]=out[25]=out[26]=out[27]=out[29]=NAN;
        return;
    }
    for(int j=0;j<n;j++){
        int k=age[j];
        double frac=history[6*k],d=history[6*k+1],mat=history[6*k+3];
        out[AGEWIDTH+k]++;
        out[24]+=exp(p[j].x)*frac;
        out[25]+=p[j].x+log(frac);
        out[28]+=d;
        out[29]+=k;
        if(mat>0.){
            out[22]++;
            out[23]+=p[j].assignment==0;
            out[26]+=exp(p[j].x);
            out[27]+=p[j].x;
        }
    }
    out[24]/=n;out[25]/=n;
    if(out[22]>0.){out[26]/=out[22];out[27]/=out[22];}
    else out[26]=out[27]=NAN;
    out[29]/=n;
}
API int ages(const int32_t *dims,const double *pars,const double *table,const double *food,
 const double *init,const double *stocks,const double *latent,const int32_t *sexes,
 const int32_t *stage,const double *spread,const double *history,const double *K,const int32_t *times,
 double *stats,double *last,double *lastR,double *lastG,int32_t *roles,int32_t *lastage,
 int32_t *meta,double *diag,uint64_t seed){
    Config c=parse_cfg(dims,pars);
    int L=dims[13],pairing=dims[14],randomize=dims[15],stages=dims[16];
    if(L<1||L>64||pairing<0||pairing>3||stages<1||stages>80)return -17;
    Source rng={seed,0,0.};
    const int cap=c.maximum,d=c.d,g=c.g,Q=d*g,W=2*Q+8;
    const size_t slab=(size_t)c.nx*c.nh*c.nz*W;
    const double *growth=food,*src=food+Q,*renew=src+d,*T=renew+g;
    double *work=(double*)malloc(((size_t)cap*(W+3)+5*Q)*sizeof(double));
    Body *pop=(Body*)malloc(2*(size_t)cap*sizeof(Body));
    Pair *sel=(Pair*)malloc(2*(size_t)cap*sizeof(Pair));
    double *coeff=(double*)malloc(2*(size_t)cap*6*L*sizeof(double));
    int32_t *age=(int32_t*)malloc(2*(size_t)cap*sizeof(int32_t));
    if(!work||!pop||!sel||!coeff||!age){
        free(work);free(pop);free(sel);free(coeff);free(age);return -20;
    }
    double *inv=work+((size_t)cap*W),*weight=inv+cap,*surv=weight+cap,*R=surv+cap,*R1=R+Q,*hz=R1+Q,*left=hz+Q,*avail=left+Q;
    Body *now=pop,*next=pop+cap;
    double *G=coeff,*G1=coeff+(size_t)cap*6*L;
    int32_t *ag=age,*ag1=age+cap;
    int n=c.n0;
    memcpy(R,stocks,Q*sizeof(double));
    memcpy(G,latent,(size_t)n*6*L*sizeof(double));
    memcpy(ag,stage,n*sizeof(int32_t));
    for(int j=0;j<n;j++){
        Body u={init[3*j],init[3*j+1],init[3*j+2],-1,-1,sexes[j]};
        now[j]=u;
    }
    long long count=0,births=0,held=0;
    int dead=n?-1:0,least=n,status=0,at=0,reproductive=dead;
    for(int i=0;i<=c.T;i++){
        if(at<c.nt&&times[at]==i){
            age_description(&c,n,L,stages,now,ag,G,history,R,dead,stats+(AGEWIDTH+stages)*at);
            at++;
        }
        int males=0;
        double eff=0.;
        for(int j=0;j<n;j++){
            males+=now[j].assignment;
            eff+=history[6*ag[j]+1];
        }
        if(pairing&&n&&reproductive<0&&(!males||males==n))reproductive=i;
        if(i==c.T)break;
        if(!n)continue;
        count+=n;
        double den=1.+c.inter*eff/c.scale;
        memset(hz,0,Q*sizeof(double));
        for(int j=0;j<n;j++){
            double *row=work+(size_t)j*W;
            interpolate(&c,table+(size_t)ag[j]*slab,now+j,Q,row);
            inv[j]=1./(den+dot(row+Q,R,Q)/row[2*Q+1]);
            const double e=history[6*ag[j]+1]*inv[j]/c.scale;
            for(int k=0;k<Q;k++)hz[k]+=row[k]*e;
        }
        for(int k=0;k<Q;k++){
            left[k]=R[k]*exp(-hz[k]);
            avail[k]=R[k]*(hz[k]>0.?-expm1(-hz[k])/hz[k]:1.);
        }
        for(int j=0;j<n;j++){
            const double *row=work+(size_t)j*W;
            const double *life=history+6*ag[j];
            double fit=dot(row+Q,avail,Q)*inv[j]/row[2*Q];
            double z=(1.-life[1])*life[5]+life[1]*fit;
            weight[j]=life[3]*(c.beta==1.?z:pow(z,c.beta));
            surv[j]=ag[j]+1<stages?-expm1(life[2]*(life[4]==1.?z:pow(z,life[4]))):0.;
            if(i==0){
                diag[j]=weight[j];diag[j+cap]=surv[j];diag[j+cap*2]=fit;
            }
        }
        for(int p=0;p<g;p++){
            double sum=0.;int off=p*d;
            for(int k=0;k<d;k++)sum+=left[off+k];
            double factor=1./(1.+renew[p]*sum/K[g*i+p]);
            for(int k=0;k<d;k++)left[off+k]*=factor*growth[off+k];
            for(int k=0;k<d;k++)R1[off+k]=(1.-c.imm)*dot(left+off,T+d*k,d)+c.imm*K[g*i+p]*src[k];
        }
        int born=new_cohort(&c,&rng,n,L,pairing,randomize,spread,now,G,weight,sel,next,G1);
        if(born<0){status=born;break;}
        births+=born;
        for(int j=0;j<born;j++)ag1[j]=0;
        int total=born;
        for(int j=0;j<n;j++)if(unif(&rng)<surv[j]){
            if(total>=cap){status=-12;break;}
            next[total]=now[j];
            next[total].a=j;next[total].b=-1;
            ag1[total]=ag[j]+1;
            memcpy(G1+(size_t)total*6*L,G+(size_t)j*6*L,6*L*sizeof(double));
            total++;held++;
        }
        if(status)break;
        n=total;
        if(n==0){dead=i+1;if(reproductive<0)reproductive=dead;}
        if(n<least)least=n;
        Body *bp=now;now=next;next=bp;
        double *v=G;G=G1;G1=v;
        v=R;R=R1;R1=v;
        int32_t *age0=ag;ag=ag1;ag1=age0;
    }
    if(status==0){
        for(int j=0;j<n;j++){
            last[j*3]=now[j].x;last[j*3+1]=now[j].h;last[j*3+2]=now[j].z;
            roles[j*3]=now[j].a;roles[j*3+1]=now[j].b;roles[j*3+2]=now[j].assignment;
        }
        memcpy(lastR,R,Q*sizeof(double));memcpy(lastG,G,(size_t)n*6*L*sizeof(double));
        memcpy(lastage,ag,n*sizeof(int32_t));
        meta[0]=n;meta[1]=dead;meta[2]=least;meta[3]=at;meta[4]=reproductive;
        diag[cap*3]=(double)count;diag[cap*3+1]=(double)births;diag[cap*3+2]=(double)held;
    }
    free(work);free(pop);free(sel);free(coeff);free(age);
    return status;
}