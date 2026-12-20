// Standalone diagnostic for this serial, double-precision ODE 0.15 build. GPL-3.0.
// The generated "fixed_box.h" uses the affine-interval branch of our contact
// projection solver, with no Coulomb-disk projection and no f-index update.
#pragma once
#include "fixed_box.h"
namespace apx_box {
using apx_fixed::MAXN;
using apx_fixed::MAXK;
struct Audit {
    alignas(64) double A[MAXN][MAXN];
    double b[2*MAXN],limits[2*MAXN],frozen[2*MAXN],pre[MAXN],post[MAXN],stage[MAXN],probe[MAXK];
    int initial[MAXN],dummy[MAXN],n;
    int calls=0,errors=0,friction=0,dep=0,save=0;
    bool bad=false,active=false,full=false,update=true;
    apx_fixed::System model;
    FILE *events=nullptr,*log=nullptr,*examples=nullptr;
    void start(int m,int pitch,double *mat,double *bx,double *lh,int *idx) {
        if(!calls) {
            full=std::getenv("APEX_BOX_FULL")!=nullptr;
            update=std::getenv("APEX_BOX_PASSIVE")==nullptr;
            model.eps=1.e-12;model.sample=false;
            log=std::fopen("box.csv","wb");
            events=std::fopen("events.bin","wb");
            if(full)examples=std::fopen("systems.bin","wb");
            if(!log||!events||(full&&!examples))std::exit(67);
            std::fprintf(log,"call,n,k,phase,dependent,native,repaired,before_free,after_free,change_N,scale_N,update\n");
        }
        calls++;n=m;bad=false;dep=0;active=false;
        if(n>=MAXN)std::exit(62);
        for(int i=0;i<n;i++) {
            std::memcpy(A[i],mat+i*pitch,(i+1)*sizeof(double));
            b[2*i]=bx[2*i];b[2*i+1]=0.;
            limits[2*i]=lh[2*i];limits[2*i+1]=lh[2*i+1];
            dummy[i]=-1;initial[i]=idx?idx[i]:-1;
            if(initial[i]>=0)dep++;
        }
    }
    void map_bounds(const unsigned *perm,const double *lh,bool hit) {
        if(!bad)return;
        active=hit;
        for(int i=0;i<n;i++){
            int j=perm[i];
            frozen[2*j]=lh[2*i];frozen[2*j+1]=lh[2*i+1];
            if(initial[j]<0&&(limits[2*j]!=lh[2*i]||limits[2*j+1]!=lh[2*i+1]))std::exit(63);
        }
    }
    double free_error(const double* u) {
        double worst=0.;
        for(int i=0;i<model.e;i++) {
            int j=model.perm[i];
            double d=-b[2*j],sc=1.+std::fabs(d);
            for(int q=0;q<n;q++) {
                double r=(j>=q?A[j][q]:A[q][j])*u[q];
                d+=r;sc+=std::fabs(r);
            }
            worst=std::max(worst,std::fabs(d)/sc);
        }
        return worst;
    }
    void finish(double *bx,double* outer) {
        if(!bad)return;
        errors++;
        if(outer)std::exit(64);
        for(int i=0;i<n;i++){pre[i]=bx[2*i+1];stage[i]=0.;}
        // A failure before the first friction index needs the normal-only solution first.
        if(!active && dep) {
            for(int i=0;i<n;i++)if(initial[i]>=0)frozen[2*i]=frozen[2*i+1]=0.;
            model.run(n,MAXN,&A[0][0],b,frozen,dummy);
            if(model.error()>model.eps)std::exit(65);
            for(int i=0;i<n;i++)stage[i]=b[2*i+1];
            for(int i=0;i<n;i++)if(initial[i]>=0) {
                double t=std::fabs(limits[2*i+1]*stage[initial[i]]);
                frozen[2*i]=-t;frozen[2*i+1]=t;
            }
        }
        model.run(n,MAXN,&A[0][0],b,frozen,dummy);
        double repaired=model.error();
        int e=model.e,k=model.k;
        double diff=0.,scale=1.;
        for(int i=0;i<n;i++){
            post[i]=b[2*i+1];
            diff=std::max(diff,std::fabs(post[i]-pre[i]));
            scale=std::max(scale,std::fabs(post[i]));
        }
        for(int j=0;j<k;j++)probe[j]=pre[model.perm[e+j]];
        model.projection(probe,false);
        double rmax=0.,sc=1.;
        for(int j=0;j<k;j++){
            rmax=std::max(rmax,std::fabs(model.r[j]));sc=std::max(sc,std::fabs(probe[j]));
        }
        double oldfree=free_error(pre),newfree=free_error(post);
        std::fprintf(log,"%d,%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d\n",calls,n,k,int(active),dep,rmax/sc,repaired,oldfree,newfree,diff,scale,int(update));
        // Full reduced matrix, b, box limits and old/new iterates. All rows in original bounded order.
        std::fwrite(&k,4,1,events);
        for(int j=0;j<k;j++)std::fwrite(&model.H[e+j][e],8,k+1,events);
        for(auto p : {model.lo,model.hi,probe,model.x})std::fwrite(p,8,k,events);
        if(full) {
            std::fwrite(&n,4,1,examples);
            for(int j=0;j<n;j++)std::fwrite(A[j],8,j+1,examples);
            std::fwrite(b,8,2*n,examples);std::fwrite(initial,4,n,examples);
            std::fwrite(limits,8,2*n,examples);std::fwrite(frozen,8,2*n,examples);
            std::fwrite(pre,8,n,examples);std::fwrite(stage,8,n,examples);save++;
        }
        if(!std::isfinite(repaired)||repaired>model.eps||newfree>1.e-7)std::exit(66);
        if(update)for(int i=0;i<n;i++)bx[2*i+1]=post[i];
    }
    ~Audit(){
        if(events)std::fclose(events);
        if(examples)std::fclose(examples);
        if(log)std::fclose(log);
    }
};
static Audit watch;
}
