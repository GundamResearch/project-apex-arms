/* Alternative model of additive effects in a finite, randomly paired population.
   No allele sequences or species-specific genes. Use after draws.h & individuals.c.
   Coordinates depend on synthetic continuous coefficients and residual variation.
*/
#define OBSWIDTH 22
static void describe_quantitative(const Config *cfg,const Body *pop,const double *g,int L,
        int n,const double *stocks,int dead,double *out){
    describe(cfg,pop,n,stocks,out,dead);
    for(int b=14;b<OBSWIDTH;b++)out[b]=n?0.:NAN;
    if(!n)return;
    for(int j=0;j<n;j++){
        out[20]+=pop[j].assignment==0;
        for(int k=0;k<3;k++){
            const double *p=g+((size_t)j*3+k)*2*L;
            double z=0.;
            for(int a=0;a<2*L;a++)z+=p[a];
            out[14+k]+=z;out[17+k]+=z*z;
        }
        if(fabs(pop[j].x-cfg->lo[0])<.1||fabs(cfg->hi[0]-pop[j].x)<.1)out[21]++;
    }
    for(int k=0;k<3;k++){
        out[14+k]/=n;
        out[17+k]=sqrt(fmax(0.,out[17+k]/n-out[14+k]*out[14+k]));
    }
    out[21]/=n;
}
static int new_cohort(const Config *m,Source *rng,int n,int L,int pairing,int randomize,
     const double *sd,const Body *parent,const double *g,const double *rel,
     Pair *tmp,Body *child,double *g2){
    Pair *a=tmp,*b=tmp+m->maximum;
    int i1=0,i2=0;double v=0.,w=0.;
    for(int i=0;i<n;i++){
        if(!pairing||parent[i].assignment==0){
            v+=rel[i];a[i1].i=i;a[i1].weight=v;i1++;
        }else{
            w+=rel[i];b[i2].i=i;b[i2].weight=w;i2++;
        }
    }
    if(!pairing){b=a;i2=i1;w=v;}
    if(i1==0||i2==0||v==0.||w==0.)return 0;
    const double mean=pairing==0?v:(pairing==1?v+w:(pairing==2?2.*v:4.*v*w/(v+w)));
    if(!isfinite(mean)||mean>1.e8)return -11;
    int next=pois(rng,mean);
    if(next>m->maximum)return -12;
    for(int j=0;j<next;j++){
        double ua=unif(rng),ub=unif(rng);
        int u=randomize?a[(int)(ua*i1)].i:choose(a,i1,ua*v);
        int t=randomize?b[(int)(ub*i2)].i:choose(b,i2,ub*w);
        double val[3];
        for(int k=0;k<3;k++){
            const double *f=g+((size_t)u*3+k)*2*L;
            const double *h=g+((size_t)t*3+k)*2*L;
            double *z=g2+((size_t)j*3+k)*2*L;
            uint64_t p=next_word(rng),q=next_word(rng);
            for(int r=0;r<L;r++){
                z[2*r]=f[2*r+(p&1)];z[2*r+1]=h[2*r+(q&1)];p>>=1;q>>=1;
            }
            const int pos=(int)(unif(rng)*(2*L));
            z[pos]+=sd[k]*gauss(rng);
            double breeding=0.;
            for(int r=0;r<2*L;r++)breeding+=z[r];
            val[k]=breeding+sd[k+3]*gauss(rng);
            if(!isfinite(val[k]) || fabs(val[k])>1.e4)return -14;
        }
        Body entry={mirror(val[0],m->lo[0],m->hi[0]),mirror(val[1],m->lo[1],m->hi[1]),
                    mirror(val[2],m->lo[2],m->hi[2]),u,t,(int)(next_word(rng)>>63)};
        child[j]=entry;
    }
    return next;
}
API int quantitative(const int32_t *dims,const double *pars,const double *tab,const double *food,
 const double *init,const double *stocks,const double *latent,const int32_t *sexes,const double *spread,
 const double *K,const int32_t *times,double *stats,double *last,double *lastR,double *lastG,int32_t *roles,
 int32_t *meta,double *diag,uint64_t seed){
    Config c=parse_cfg(dims,pars);
    int L=dims[13],pairing=dims[14],randomize=dims[15];
    if(L<1 || L>64 || pairing<0 || pairing>3 || c.overlap)return -17;
    Source rng={seed,0,0.};
    const int cap=c.maximum,d=c.d,g=c.g,Q=d*g,W=2*Q+8;
    const double *growth=food,*src=food+Q,*renew=src+d,*T=renew+g;
    double *work=(double*)malloc(((size_t)cap*(W+2)+5*Q)*sizeof(double));
    Body *pop=(Body*)malloc(2*(size_t)cap*sizeof(Body));
    Pair *sel=(Pair*)malloc(2*(size_t)cap*sizeof(Pair));
    double *coeff=(double*)malloc(2*(size_t)cap*6*L*sizeof(double));
    if(!work||!pop||!sel||!coeff){free(work);free(pop);free(sel);free(coeff);return -20;}
    double *inv=work+((size_t)cap*W),*weight=inv+cap,*R=weight+cap,*R1=R+Q,*hz=R1+Q,*left=hz+Q,*avail=left+Q;
    Body *now=pop,*next=pop+cap;
    double *G=coeff,*G1=coeff+(size_t)cap*6*L;
    int n=c.n0;
    memcpy(R,stocks,Q*sizeof(double));
    memcpy(G,latent,(size_t)n*6*L*sizeof(double));
    for(int j=0;j<n;j++){
        Body u={init[3*j],init[3*j+1],init[3*j+2],-1,-1,sexes[j]};
        now[j]=u;
    }
    long long count=0;
    int dead=n?-1:0,least=n,status=0,at=0,reproductive=dead;
    for(int i=0;i<=c.T;i++){
        if(at<c.nt&&times[at]==i){
            describe_quantitative(&c,now,G,L,n,R,dead,stats+OBSWIDTH*at);
            at++;
        }
        if(pairing && n && reproductive<0){
            int share=0;
            for(int j=0;j<n;j++)share+=now[j].assignment;
            if(share==0||share==n)reproductive=i;
        }
        if(i==c.T)break;
        if(n==0)continue;
        count+=n;
        double den=1.+c.inter*n/c.scale;
        memset(hz,0,Q*sizeof(double));
        for(int j=0;j<n;j++){
            double *row=work+(size_t)j*W;
            interpolate(&c,tab,now+j,Q,row);
            inv[j]=1./(den+dot(row+Q,R,Q)/row[2*Q+1]);
            const double e=inv[j]/c.scale;
            for(int k=0;k<Q;k++)hz[k]+=row[k]*e;
        }
        for(int k=0;k<Q;k++){
            left[k]=R[k]*exp(-hz[k]);
            avail[k]=R[k]*(hz[k]>0.?-expm1(-hz[k])/hz[k]:1.);
        }
        for(int j=0;j<n;j++){
            const double *row=work+(size_t)j*W;
            double fit=dot(row+Q,avail,Q)*inv[j]/row[2*Q];
            weight[j]=c.survival+(1.-c.survival)*(c.beta==1.?fit:pow(fit,c.beta));
            if(i==0)diag[j]=weight[j];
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
        n=born;
        if(n==0){dead=i+1;if(reproductive<0)reproductive=dead;}
        if(n<least)least=n;
        Body *bp=now;now=next;next=bp;
        double *v=G;G=G1;G1=v;
        v=R;R=R1;R1=v;
    }
    if(status==0){
        for(int j=0;j<n;j++){
            last[j*3]=now[j].x;last[j*3+1]=now[j].h;last[j*3+2]=now[j].z;
            roles[j*3]=now[j].a;roles[j*3+1]=now[j].b;roles[j*3+2]=now[j].assignment;
        }
        memcpy(lastR,R,Q*sizeof(double));memcpy(lastG,G,(size_t)n*6*L*sizeof(double));
        meta[0]=n;meta[1]=dead;meta[2]=least;meta[3]=at;meta[4]=reproductive;
        diag[cap]=(double)count;
    }
    free(work);free(pop);free(sel);free(coeff);
    return status;
}