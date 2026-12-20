/* Numerical check. Store normalized frequencies, log total and stocks independently.
   Compile with engine.c for its vector primitives. The time step is written here. */
API int normalized(const int32_t *dims,const double *pars,const double *strike,
    const double *edible,const double *cost,const double *limit,const double *capacity,
    const double *growth,const double *source,const double *renew,const double *diffusion,
    const double *start,const int32_t *times,double *states,double *logs){
    int nx=dims[0],nh=dims[1],nz=dims[2],d=dims[3],g=dims[4],end=dims[5],at=0;
    int n=nx*nh*nz,Q=g*d;
    double *mem=(double*)malloc(((size_t)n*4+3*Q)*sizeof(double));
    if(!mem)return -3;
    double *freq=mem,*tmp=freq+n,*fx=tmp+n,*inv=fx+n,*u=inv+n,*food=u+Q,*remain=food+Q;
    double initial=sum(start,n),log_amount=log(initial);
    double s0=pars[0],b=pars[1],gamma=pars[2],immigration=pars[3];
    for(int i=0;i<n;++i)freq[i]=start[i]/initial;
    memcpy(u,start+n,Q*sizeof(double));
    const int stride[3]={nh*nz,nz,1};
    for(int step=0;step<=end;step++){
        if(at<dims[6]&&times[at]==step){
            double *where=states+(size_t)at*(n+Q);
            memcpy(where,freq,n*sizeof(double));memcpy(where+n,u,Q*sizeof(double));
            logs[at++]=log_amount;
        }
        if(step==end)break;
        double density=exp(log_amount);
        // If exp(log_amount) rounds to zero, feedback on resource pressure
        // and interference vanishes. Frequencies and log growth remain defined.
        energy_dot(n,Q,edible,u,fx);
        for(int i=0;i<n;i++)inv[i]=1./(1.+gamma*density+fx[i]/limit[i]);
        for(int i=0;i<n;i++)tmp[i]=freq[i]*inv[i];
        for(int i=0;i<Q;i++){
            double intensity=density*debit(n,strike+(size_t)n*i,tmp);
            food[i]=u[i]*(intensity==0.?1.:-expm1(-intensity)/intensity);
            remain[i]=u[i]*exp(-intensity);
        }
        energy_dot(n,Q,edible,food,fx);
        for(int i=0;i<n;i++)tmp[i]=freq[i]*(s0+(1.-s0)*pow(fx[i]*inv[i]/cost[i],b));
        double *p=tmp,*v=freq;
        for(int k=0;k<3;k++){
            for(int iter=0;iter<dims[8+k];iter++){
                diffuse(v,p,n,stride[k],dims[k],pars[4+k]);
                double *sw=v;v=p;p=sw;
            }
        }
        double gain=sum(p,n);
        if(!(gain>0.)||!isfinite(gain)){free(mem);return -6;}
        log_amount+=log(gain);
        for(int i=0;i<n;i++)freq[i]=p[i]/gain;
        for(int j=0;j<g;j++){
            int o=j*d;double K=capacity[step*g+j];
            double den=1.+renew[j]*sum(remain+o,d)/K;
            for(int r=0;r<d;r++)food[o+r]=remain[o+r]*growth[o+r]/den;
            for(int r=0;r<d;r++)u[o+r]=(1.-immigration)*debit(d,food+o,diffusion+d*r)+immigration*K*source[r];
        }
    }
    free(mem);return at==dims[6]?0:-8;
}
