/* Moment approximation to the additive process.
   Use the pure six-point cubature in phenotype space, with variation split
   between inherited and residual. No state is imported from a future cohort. */
#define CN 14
API int moments(const int32_t *dims,const double *pars,const double *tab,const double *food,
 const double *initial,const double *profile,const double *K,const int32_t *times,const int32_t *opt,
 double *stats,double *lastR,double *diag,const uint64_t *seed){
    Config c=parse_cfg(dims,pars);
    const int d=c.d,g=c.g,Q=d*g,W=2*Q+8;
    const double *growth=food,*src=food+Q,*renew=src+d,*T=renew+g;
    const int mode=opt[0],noise=opt[1],ntrial=opt[2],pooled=opt[3];
    double *work=(double*)malloc((6*(size_t)W+5*Q)*sizeof(double));
    if(!work)return -20;
    double *R=work+6*W,*R1=R+Q,*hz=R1+Q,*left=hz+Q,*avail=left+Q;
    const long long jump=(long long)c.nt*CN;
    for(int trial=0;trial<ntrial;trial++){
        Source rng={seed[trial],0,0.};
        int at=0,dead=-1,stop=0;
        double n=initial[0],lastk=c.scale;
        double trait[3],G[3],grad[3]={0.,0.,0.};
        for(int i=0;i<3;i++){trait[i]=initial[i+1];G[i]=initial[i+4];}
        memcpy(R,initial+7,Q*sizeof(double));
        double mean=1.,reflected=0.,nref=0.;
        if(noise && !pooled && (n<2.||unif(&rng)<exp2(1.-n)))stop=1;
        if(n<=0.)dead=0;
        int steps=0;
        for(int t=0;t<=c.T;t++){
            if(at<c.nt && t==times[at]){
                double *out=stats+trial*jump+at*CN;
                out[0]=n;
                for(int i=0;i<3;i++){out[1+i]=n?trait[i]:NAN;out[4+i]=n?G[i]:NAN;out[7+i]=n?grad[i]:NAN;}
                out[10]=n?n/lastk:0.;out[11]=n?mean:NAN;out[12]=reflected;out[13]=nref;
                at++;
            }
            if(t==c.T)break;
            if(n<=0.)continue;
            if(stop){dead=t+1;n=0.;continue;}
            const double *regime=profile+6*t;
            const double kappa=regime[0],selective=regime[1],snoise=regime[2];
            const double density=n/lastk;
            n*=kappa/lastk;lastk=kappa;
            // Current density remains constant on scale changes.
            double inv[6],weights[6],width[3];
            memset(hz,0,Q*sizeof(double));
            for(int i=0;i<3;i++){
                if(mode==2)G[i]=2.*n*regime[3+i];
                width[i]=sqrt(3.*(G[i]+initial[7+Q+i]));
                if(!isfinite(width[i])){free(work);return -17;}
            }
            steps++;
            double intercept=1.+c.inter*density;
            for(int j=0;j<6;j++){
                int axis=j/2;
                double a[3];
                for(int i=0;i<3;i++){
                    double w=trait[i]+(i==axis?(j%2?width[i]:-width[i]):0.);
                    if(fabs(w)>100.){free(work);return -18;}
                    a[i]=mirror(w,c.lo[i],c.hi[i]);
                    if(w!=a[i])reflected+=1.;
                    nref+=1.;
                }
                Body p={a[0],a[1],a[2],-1,-1,0};
                double *row=work+j*W;
                interpolate(&c,tab,&p,Q,row);
                inv[j]=1./(intercept+dot(row+Q,R,Q)/row[2*Q+1]);
                for(int i=0;i<Q;i++)hz[i]+=row[i]*(density*inv[j]/6.);
            }
            for(int i=0;i<Q;i++){
                left[i]=R[i]*exp(-hz[i]);
                avail[i]=R[i]*(hz[i]>0.?-expm1(-hz[i])/hz[i]:1.);
            }
            mean=0.;
            for(int j=0;j<6;j++){
                const double *row=work+j*W;
                const double fit=dot(row+Q,avail,Q)*inv[j]/row[2*Q];
                weights[j]=c.survival+(1.-c.survival)*(c.beta==1.?fit:pow(fit,c.beta));
                mean+=weights[j]/6.;
            }
            for(int p=0;p<g;p++){
                double sum=0.;int off=p*d;
                for(int i=0;i<d;i++)sum+=left[off+i];
                double factor=1./(1.+renew[p]*sum/K[g*t+p]);
                for(int i=0;i<d;i++)left[off+i]*=factor*growth[off+i];
                for(int i=0;i<d;i++)R1[off+i]=(1.-c.imm)*dot(left+off,T+d*i,d)+c.imm*K[g*t+p]*src[i];
            }
            double *tmp=R;R=R1;R1=tmp;
            if(!isfinite(n*mean) || n*mean>1.e8){free(work);return -19;}
            double next=(noise?pois(&rng,n*mean):n*mean);
            for(int i=0;i<3;i++){
                grad[i]=width[i]>0.?(weights[2*i+1]-weights[2*i])/(2.*width[i]*mean):0.;
                trait[i]+=selective*G[i]*grad[i];
                if(noise==2 && next>0.)trait[i]+=snoise*sqrt((G[i]+regime[3+i])/next)*gauss(&rng);
                if(mode==0)G[i]=fmax(0.,1.-.5/fmax(n,1.))*G[i]+regime[3+i];
            }
            n=next;
            if(noise && !pooled && (n<2.||unif(&rng)<exp2(1.-n)))stop=1;
            if(n<=0.){dead=t+1;n=0.;}
        }
        if(at!=c.nt){free(work);return -15;}
        memcpy(lastR+trial*Q,R,Q*sizeof(double));
        diag[3*trial]=dead;diag[3*trial+1]=steps;diag[3*trial+2]=stop;
    }
    free(work);return 0;
}
