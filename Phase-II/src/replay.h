/* AS. Same state, eight switches, no extra random draws. The calling code
   uses only the two unmodified extreme paths. Bit 0 selects reach.
   Bit 1 selects control at V>=0. Bit 2 selects control at V<0.
   0 denotes the minus rule, 1 the plus rule. Each parental distribution
   is recomputed with the switched cohort competing against itself. */
#define AS_W 37
static int assess(const Config *c,const double *tab,const double *more,
       int n,int L,const Body *now,const double *G,const double *R,double den,
       const double *work,const double *inv,const double *weight,
       double *area,double *out,int active){
    const int Q=c->g*c->d,W=2*Q+8,M=c->maximum;
    if(Q!=88||L!=16||n<2||M<n||c->beta!=1.)return -31;
    double *a=area+3*(size_t)M*W,*spare=a+3*M;
    double total[2][3]={{0}},num[2]={0};
    double loss[4][2][88]={0},pay[4][88];
    const double *rows[4],*inverse[4];int idx=0;
    int side[2048];
    if(n>2048)return -32;
    for(int j=0;j<n;j++){
        int sex=now[j].assignment;num[sex]++;
        double V=tab[14]*now[j].x+tab[15]*now[j].h-tab[16];
        side[j]=V<0.;
        out[30]+=side[j]/(double)n;
        out[31]+=V/n;out[32]+=now[j].h/n;
        out[33]+=(double)side[j];out[34]+=1.;
        for(int k=0;k<3;k++){
            const double *p=G+((size_t)j*3+k)*2*L;
            double v=0.;
            for(int r=0;r<2*L;r++)v+=p[r];
            a[3*j+k]=v;total[sex][k]+=v;
        }
    }
    if(num[0]==0.||num[1]==0.)return -33;
    double balanced[3];
    for(int k=0;k<3;k++){
        balanced[k]=.5*(total[0][k]/num[0]+total[1][k]/num[1]);
        out[k]+=balanced[k]-(total[0][k]+total[1][k])/n;
    }
    for(int comb=0;comb<4;comb++){
        if(comb==active){rows[comb]=work;inverse[comb]=inv;}
        else{
            double *r=area+(size_t)idx*M*W;
            double *iv=spare+idx*M;
            const double *model=more+comb*(204+2*Q+c->g+20);
            for(int j=0;j<n;j++){
                double *w=r+(size_t)j*W;
                interpolate(c,model,now+j,Q,w);
                iv[j]=1./(den+dot(w+Q,R,Q)/w[2*Q+1]);
            }
            rows[comb]=r;inverse[comb]=iv;idx++;
        }
        for(int j=0;j<n;j++){
            const double *row=rows[comb]+(size_t)j*W;
            const double e=inverse[comb][j]/c->scale;
            double *hz=loss[comb][side[j]];
            for(int k=0;k<Q;k++)hz[k]+=row[k]*e;
        }
    }
    for(int r=0;r<2;r++){
        for(int u=0;u<4;u++){
            int p=r+2*(u&1),m=r+(u&2);
            for(int k=0;k<Q;k++){
                double hz=loss[p][0][k]+loss[m][1][k];
                pay[u][k]=R[k]*(hz>0.?-expm1(-hz)/hz:1.);
            }
        }
        double sums[4][2][3]={0},mass[4][2]={0};
        for(int j=0;j<n;j++){
            int sex=now[j].assignment;
            for(int u=0;u<4;u++){
                int comb=r+2*((u>>side[j])&1);
                const double *row=rows[comb]+(size_t)j*W;
                double fit=dot(row+Q,pay[u],Q)*inverse[comb][j]/row[2*Q];
                double w=c->survival+(1.-c->survival)*fit;
                if((active==0&&r==0&&u==0)||(active==3&&r==1&&u==3)){
                    out[35]=fmax(out[35],fabs(weight[j]-w));w=weight[j];
                }
                mass[u][sex]+=w;
                for(int k=0;k<3;k++)sums[u][sex][k]+=w*a[3*j+k];
            }
        }
        for(int u=0;u<4;u++)for(int k=0;k<3;k++){
            double e=.5*(sums[u][0][k]/mass[u][0]+sums[u][1][k]/mass[u][1]);
            out[3+3*(r+2*u)+k]+=e-balanced[k];
            if((active==0&&r==0&&u==0)||(active==3&&r==1&&u==3))out[27+k]-=e;
        }
    }
    out[36]+=1.;
    return 0;
}
static void add_realized(int n,const double *g,int L,double *out){
    double totals[3]={0.};
    for(int j=0;j<n;j++)for(int k=0;k<3;k++){
        double v=0.;const double *p=g+((size_t)j*3+k)*2*L;
        for(int r=0;r<2*L;r++)v+=p[r];
        totals[k]+=v;
    }
    for(int k=0;k<3;k++)out[27+k]+=totals[k]/n;
}
