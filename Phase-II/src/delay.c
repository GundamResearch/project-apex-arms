/* AR. Continue AQ after fixation and record both types of first passage.
   The draws are used only when scale>0. All ecological inputs are copied in. */
#ifdef _WIN32
#define APEX_REPORT __declspec(dllexport)
#else
#define APEX_REPORT __attribute__((visibility("default")))
#endif
#include <string.h>
APEX_REPORT int clock_run(const double *par,const double *body,const double *init,
 int scale,uint64_t seed,const int *snapshot,int m,int end,double *dst,double *meta){
    const double survival=par[0],power=par[1],interf=par[2],imm=par[3];
    const double *cap=par+4,*k=par+6,*grow=par+8,*source=par+24,*T=par+32;
    Source rng={seed,0,0.};
    double n[3],r[16],fitness[3]={1.,1.,1.};
    memcpy(n,init,3*sizeof(double));memcpy(r,init+3,16*sizeof(double));
    if(scale>0){for(int i=0;i<3;i++)n[i]=round(n[i]*scale);}
    int middle=0,flank=0,first=0,mask=7,dead=0,j=0,t=0;
    double work=0.,den[3],loss[16],tmp[16],pay[16];
    for(;;){
        const double div=scale>0?1./scale:1.;
        if(j<m && t==snapshot[j]){
            double *row=dst+22*j;
            for(int i=0;i<3;i++){row[i]=n[i]*div;row[i+19]=fitness[i];}
            memcpy(row+3,r,sizeof(r));++j;
        }
        if(t>=end)break;
        double number=(n[0]+n[1]+n[2])*div;
        for(int q=0;q<16;q++)loss[q]=0.;
        for(int i=0;i<3;i++){
            const double *v=body+34*i;
            double num=0.;
            for(int q=0;q<16;q++)num+=r[q]*v[16+q];
            den[i]=1.+interf*number+num/v[33];
            double effect=n[i]*div/den[i];
            for(int q=0;q<16;q++)loss[q]+=effect*v[q];
        }
        for(int q=0;q<16;q++){
            const double removed=-expm1(-loss[q]);
            pay[q]=r[q]*(loss[q]>0.?removed/loss[q]:1.);
            tmp[q]=r[q]*(1.-removed);
        }
        mask=0;
        for(int i=0;i<3;i++){
            const double *v=body+34*i;
            double amt=0.;
            for(int q=0;q<16;q++)amt+=v[16+q]*pay[q];
            double factor=amt/(den[i]*v[32]);
            fitness[i]=survival+(1.-survival)*(power==1.?factor:pow(factor,power));
            if(n[i]>0.)work+=1.;
            double mu=n[i]*fitness[i];
            if(!isfinite(mu) || mu<0. || mu>1.e8)return -2;
            n[i]=scale>0?(double)pois(&rng,mu):mu;
            if(n[i]>0.)mask|=1<<i;
        }
        for(int g=0;g<2;g++){
            double sum=0.;
            for(int i=0;i<8;i++)sum+=tmp[g*8+i];
            double d=(1.-imm)/(1.+k[g]*sum/cap[g]);
            for(int h=0;h<8;h++){
                double a=0.;
                for(int i=0;i<8;i++)a+=grow[g*8+i]*tmp[g*8+i]*T[8*i+h];
                r[g*8+h]=d*a+imm*cap[g]*source[h];
            }
        }
        t++;
        if(!middle && !(mask&2))middle=t;
        if(!flank && (mask&5)!=5)flank=t;
        if(!first && mask!=7){first=t;dead=7-mask;}
    }
    meta[0]=first;meta[1]=dead;meta[2]=t;meta[3]=mask;meta[4]=work;
    for(int i=0;i<3;i++)meta[i+5]=n[i];
    meta[8]=middle;meta[9]=flank;
    return j;
}
