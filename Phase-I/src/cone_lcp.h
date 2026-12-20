// APEX Coulomb-disk sensitivity solver for ODE 0.15 / GaitSym. GPL-3.0.
// Restricted to this single-threaded, double precision CLI. Only called on islands
// with friction pairs. All unconstrained joint directions are eliminated before
// the semismooth solve. Original J, ERP, CFM, timestep and velocity update remain.
// This routine is not a replacement engine for general ODE geometry or motors.
#pragma once
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
namespace apx_iso {
static const int MAXN=288, MAXK=112;
static void fail(const char* msg) {std::fprintf(stderr,"APEX disk solver: %s\n",msg);std::exit(39);}
struct System {
    alignas(64) double H[MAXN][MAXN]; // permuted A|b, Schur rows at bottom
    alignas(64) double J[MAXK][MAXK];
    double x[MAXK],r[MAXK],z[MAXK],step[MAXK],lo[MAXK],hi[MAXK],rho[MAXK],xall[MAXN],trial[MAXK];
    int perm[MAXN],inv[MAXN],normal[MAXK];
    unsigned long long calls=0,iterations=0,nonsolved=0,pgs=0,proj=0;
    int maxiter=0,maxdim=0,examples=0;
    double worst=0.,cone=0.,conemax=0.,fullcheck=0.;
    int n,k,e;
    double eps=1.e-10;
    bool sample=false;
    System(){
        if(const char* f=std::getenv("APEX_CONE_EPS"))eps=std::atof(f);
        if(!(eps>=1.e-13 && eps<=1.e-5))fail("tolerance");
        sample=std::getenv("APEX_CONE_SAMPLE")!=nullptr;
    }
    ~System() {
        if(!calls)return;
        FILE* f=std::fopen("disk.csv","w");
        if(!f)return;
        std::fprintf(f,"contact_steps,newton,nonconv,fallback_sweeps,projection_checks,max_iters,max_reduced_dim,relative_residual,max_cone_violation_N,max_cone_ratio,full_constraint_residual,samples,tol\n");
        std::fprintf(f,"%llu,%llu,%llu,%llu,%llu,%d,%d,%.17g,%.17g,%.17g,%.17g,%d,%.17g\n",calls,iterations,nonsolved,pgs,proj,maxiter,maxdim,worst,cone,conemax,fullcheck,examples,eps);
        std::fclose(f);
    }
    // Pivoted gaussian solve on a small, nonsymmetric generalized Jacobian.
    bool linear() {
        for(int i=0;i<k;i++){
            int row=i; double best=std::fabs(J[i][i]);
            for(int j=i+1;j<k;j++){double c=std::fabs(J[j][i]);if(c>best){best=c;row=j;}}
            if(best<1.e-14 || !std::isfinite(best))return false;
            if(row!=i)for(int j=i;j<=k;j++)std::swap(J[i][j],J[row][j]);
            const double invd=1./J[i][i];
            for(int j=i+1;j<k;j++){
                const double w=J[j][i]*invd;if(w==0.)continue;
                for(int d=i+1;d<=k;d++)J[j][d]-=w*J[i][d];
            }
        }
        for(int u=k-1;u>=0;u--){
            double total=J[u][k];for(int d=u+1;d<k;d++)total-=J[u][d]*step[d];
            step[u]=total/J[u][u];
        }
        return true;
    }
    double gradient(int i,const double *v)const {
        const double *h=H[e+i]+e;
        double m=-h[k];
        for(int j=0;j<k;j++)m+=h[j]*v[j];
        return m;
    }
    double bound(int i,double y)const{return std::min(hi[i],std::max(lo[i],y));}
    double projection(const double* v,bool jac) {
        ++proj;
        for(int i=0;i<k;){
            const int p=normal[i];
            const double a=v[i]-rho[i]*gradient(i,v);
            if(p<0){
                r[i]=v[i]-bound(i,a);
                if(jac){
                    if(a>lo[i]&&a<hi[i])for(int j=0;j<k;j++)J[i][j]=rho[i]*H[e+i][e+j];
                    else {std::memset(J[i],0,sizeof(double)*k);J[i][i]=1.;}
                }
                ++i;continue;
            }
            const int b=i+1;
            const double c=v[b]-rho[b]*gradient(b,v),radius=hi[i]*std::max(0.,v[p]),d=std::sqrt(a*a+c*c);
            bool free=(d<=radius && radius>0.);
            if(free){
                r[i]=v[i]-a;r[b]=v[b]-c;
                if(jac)for(int j=0;j<k;j++){J[i][j]=rho[i]*H[e+i][e+j];J[b][j]=rho[b]*H[e+b][e+j];}
            } else {
                double X=0.,Y=0.,W=0.;
                if(d>0.){X=a/d;Y=c/d;W=radius/d;}
                r[i]=v[i]-radius*X;r[b]=v[b]-radius*Y;
                if(jac){
                    const double D00=W*(1.-X*X),D11=W*(1.-Y*Y),D01=-W*X*Y;
                    for(int j=0;j<k;j++){
                        double ax=(i==j?1.:0.)-rho[i]*H[e+i][e+j], ay=(b==j?1.:0.)-rho[b]*H[e+b][e+j];
                        J[i][j]=-D00*ax-D01*ay;J[b][j]=-D01*ax-D11*ay;
                    }
                    J[i][i]+=1.;J[b][b]+=1.;
                    if(v[p]>=0.){J[i][p]-=hi[i]*X;J[b][p]-=hi[i]*Y;}
                }
            }
            i+=2;
        }
        double loss=0.;
        for(int i=0;i<k;i++){loss+=r[i]*r[i];if(jac)J[i][k]=-r[i];}
        return loss;
    }
    void relax(int rounds,double mix) {
        for(int p=0;p<rounds;p++)for(int i=0;i<k;){
            double a=x[i]-rho[i]*gradient(i,x);
            if(normal[i]<0){x[i]+=mix*(bound(i,a)-x[i]);++i;}
            else {
                const int b=i+1;
                double c=x[b]-rho[b]*gradient(b,x),L=hi[i]*std::max(0.,x[normal[i]]),len=std::sqrt(a*a+c*c);
                if(len>L){a*=L/len;c*=L/len;}
                x[i]+=mix*(a-x[i]);x[b]+=mix*(c-x[b]);i+=2;
            }
        }
    }
    double error()const{
        double a=0.,b=1.;
        for(int i=0;i<k;i++){a=std::max(a,std::fabs(r[i]));b=std::max(b,std::fabs(x[i]));}
        return a/b;
    }
    void solve() {
        std::memset(x,0,sizeof(double)*k);
        relax(2,.92);
        int it=0;
        for(;it<160;it++){
            double loss=projection(x,true);
            if(!std::isfinite(loss))fail("NaN projection");
            if(error()<=eps)break;
            bool reduced=false;
            if(linear()){
                for(double scale=1.;scale>=.001;scale*=.5){
                    for(int j=0;j<k;j++)trial[j]=x[j]+scale*step[j];
                    if(projection(trial,false)<loss*(1.-1.e-4*scale)){
                        std::memcpy(x,trial,k*sizeof(double));reduced=true;break;
                    }
                }
            }
            if(!reduced || it>0 && !(it%16)){int sweeps=it<8?6:it<32?32:it<70?64:256;relax(sweeps,.86);pgs+=sweeps;}
        }
        if(it==160){
           for(int u=0;u<200;u++){
              projection(x,false);
              if(error()<=eps)break;
              relax(96,.93);pgs+=96;
           }
           projection(x,false);
        }
        double err=error();
        if(err>eps)++nonsolved;
        worst=std::max(worst,err);iterations+=it;maxiter=std::max(maxiter,it);
        for(int i=0;i<k;i++){
            xall[e+i]=x[i];
            if(normal[i]>=0){
                int p=normal[i];double s=std::sqrt(x[i]*x[i]+x[i+1]*x[i+1]);
                cone=std::max(cone,s-hi[i]*std::max(0.,x[p]));
                if(x[p]>10.)conemax=std::max(conemax,s/x[p]);
                xall[e+i+1]=x[i+1];++i;
            }
        }
    }
    bool run(int m,int pitch,double *A,double *bx,double *lh,int* idx) {
        if(!idx)return false;
        int pairs=0;
        for(int j=0;j<m;j++)if(idx[j]>=0)++pairs;
        if(!pairs)return false;
        if(m>=MAXN || pairs%2!=0)fail("full dimension or friction indices");
        calls++;n=m;e=0;
        for(int j=0;j<m;j++)if(idx[j]<0 && lh[2*j]<-1.e60 && lh[2*j+1]>1.e60)perm[e++]=j;
        int v=e;
        for(int j=0;j<m;j++)if(idx[j]>=0 || !(lh[2*j]<-1.e60 && lh[2*j+1]>1.e60))perm[v++]=j;
        if(v!=n)fail("non-finite bounds");
        k=n-e;maxdim=std::max(maxdim,k);
        if(k>=MAXK)fail("reduced dimension");
        for(int j=0;j<n;j++)inv[perm[j]]=j;
        for(int i=0;i<n;i++){
            int I=perm[i];
            for(int j=0;j<=i;j++){
                int K=perm[j];double a=I>=K?A[I*pitch+K]:A[K*pitch+I];
                H[i][j]=H[j][i]=a;
            }
            H[i][n]=bx[2*I];
        }
        // Gaussian elimination of the SPD free block. Use the lower triangle only
        // at input, since ODE leaves the other triangle unspecified.
        for(int i=0;i<e;i++){
            if(!(H[i][i]>0.))fail("nonpositive joint block");
            double d=1./H[i][i];
            for(int j=i+1;j<n;j++){
                if(H[j][i]==0.)continue;
                double w=H[j][i]*d;
                for(int u=i+1;u<=n;u++)H[j][u]-=w*H[i][u];
            }
        }
        for(int i=0;i<k;i++){
            int f=perm[e+i];
            if(!(H[e+i][e+i]>0.))fail("nonpositive Schur diagonal");
            normal[i]=idx[f]<0?-1:inv[idx[f]]-e;
            if(idx[f]>=0 && normal[i]<0)fail("free normal");
            lo[i]=lh[2*f];hi[i]=lh[2*f+1];
            rho[i]=1./H[e+i][e+i];
        }
        for(int i=0;i<k;i++)if(normal[i]>=0){
            if(i+1>=k || normal[i+1]!=normal[i] || hi[i]!=hi[i+1] || normal[i]>=i)fail("expected isotropic tangent pair");
            rho[i]=rho[i+1]=2./(H[e+i][e+i]+H[e+i+1][e+i+1]);++i;
        }
        solve();
        for(int i=e-1;i>=0;i--){
            double d=H[i][n];for(int j=i+1;j<n;j++)d-=H[i][j]*xall[j];
            xall[i]=d/H[i][i];
        }
        for(int i=0;i<n;i++)bx[2*perm[i]+1]=xall[i];
        if(sample && (calls==1 || (calls%733)==0 || error()>eps) && examples<75){
            char path[120];std::snprintf(path,sizeof(path),"contact_%03d.bin",examples++);
            FILE* f=std::fopen(path,"wb");if(!f)fail("contact sample");
            std::fwrite(&n,sizeof(int),1,f);std::fwrite(idx,sizeof(int),n,f);
            std::fwrite(lh,sizeof(double),n*2,f);std::fwrite(bx,sizeof(double),n*2,f);
            for(int i=0;i<n;i++)std::fwrite(A+i*pitch,sizeof(double),i+1,f);
            std::fclose(f);
        }
        // Unreduced equilibrium check on every 64th step having contact.
        if(calls%64==1){
            for(int j=0;j<e;j++){
                int i=perm[j];double q=-bx[2*i],base=1.+std::fabs(q);
                for(int u=0;u<n;u++){
                    double d=(i>=u?A[i*pitch+u]:A[u*pitch+i])*bx[2*u+1];q+=d;base+=std::fabs(d);
                }
                fullcheck=std::max(fullcheck,std::fabs(q)/base);
            }
        }
        return true;
    }
};
inline bool solve(unsigned n,int pitch,double* a,double* bx,double* lh,int* idx){
    static System sys;
    return sys.run(int(n),pitch,a,bx,lh,idx);
}
}
