/* Pure observer. Called once after a nonempty cohort was drawn, with
   no access to the random source. Only for separate parent roles.
   See protocol/28_transmission.md. */
#define PARTS 16
static void components(const Body *p,const Body *off,const double *g,
    const double *z,const double *w,const double *sd,int L,int n,int m,
    int uniform,double *tmp,double *out){
    for(int a=0;a<3;a++){
        double *t=out+a*PARTS;
        double sum=0.,s2=0.,total=0.,delta=0.;
        double c[2]={0.},s[2]={0.},v[2]={0.},x[2]={0.},xx[2]={0.},h[2]={0.};
        for(int j=0;j<n;j++){
            int r=p[j].assignment;
            const double *row=g+((size_t)j*3+a)*(2*L);
            double A=0.,H=0.;
            for(int k=0;k<L;k++){
                double d=row[2*k]-row[2*k+1];
                A+=row[2*k];A+=row[2*k+1];H+=d*d;
            }
            double u=uniform?1.:w[j];
            tmp[j]=A;
            c[r]+=1.;s[r]+=A;sum+=A;s2+=A*A;
            v[r]+=u;x[r]+=u*A;xx[r]+=u*A*A;h[r]+=u*H;
            total+=w[j];delta+=w[j]*A;
        }
        double fair=0.,chosen=0.,between=0.,within=0.;
        for(int r=0;r<2;r++){
            double b=x[r]/v[r];
            fair+=.5*s[r]/c[r];chosen+=.5*b;
            between+=.25*(xx[r]/v[r]-b*b);
            within+=.25*h[r]/v[r];
        }
        double made=0.,child=0.,var=0.;
        for(int j=0;j<m;j++){
            made+=.5*(tmp[off[j].a]+tmp[off[j].b]);
            const double *row=z+((size_t)j*3+a)*(2*L);
            double val=0.;
            for(int k=0;k<2*L;k++)val+=row[k];
            child+=val;var+=val*val;
        }
        made/=m;child/=m;sum/=n;var=var/m-child*child;
        double G=s2/n-sum*sum,Vm=sd[a]*sd[a],pred=(between+within+Vm)*(1.-1./m);
        t[0]=n;t[1]=m;t[2]=sum;t[3]=child;
        t[4]=fair-sum;t[5]=chosen-fair;t[6]=made-chosen;t[7]=child-made;
        t[8]=G;t[9]=var;t[10]=between;t[11]=within;t[12]=Vm;
        t[13]=pred;t[14]=G*(1.-.5/n)+Vm;t[15]=delta/total-sum;
    }
}