/* PROJECT APEX. FP64 serial or externally threaded forward kinematics.
   Independent row-major Rodrigues matrices and scalar grid deposition. */
#include <math.h>
#include <stdint.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
static void rot(const double *n,double th,double *R){
    double x=n[0],y=n[1],z=n[2],c=cos(th),s=sin(th),a=1-c;
    R[0]=a*x*x+c; R[1]=a*x*y-s*z;R[2]=a*x*z+s*y;
    R[3]=a*y*x+s*z;R[4]=a*y*y+c;R[5]=a*y*z-s*x;
    R[6]=a*z*x-s*y;R[7]=a*z*y+s*x;R[8]=a*z*z+c;
}
static void prod(const double* x,const double* y,double*z){
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)
      z[3*i+j]=x[i*3]*y[j]+x[i*3+1]*y[j+3]+x[i*3+2]*y[j+6];
}
static void mv(const double *x,const double *b,double *c){
    for(int i=0;i<3;i++)c[i]=x[3*i]*b[0]+x[3*i+1]*b[1]+x[3*i+2]*b[2];
}
static int clear(const double *p,double r,const double *h,int n){
    if(p[1]>=-r)return 0;
    for(int i=0;i<n;i++){
        const double *q=h+i*4;
        if(q[0]*p[0]+q[1]*p[1]+q[2]*p[2]+q[3]>r)return 1;
    }
    return 0;
}
static double cross3(const double *r,const double *f,const double *axis){
    return fabs((r[1]*f[2]-r[2]*f[1])*axis[0]+(r[2]*f[0]-r[0]*f[2])*axis[1]+(r[0]*f[1]-r[1]*f[0])*axis[2]);
}
EXPORT void field(const double *g,const double *angles,const double *h,const double *spec,
    double len,int n,int nf,int nx,int ny,int nz,double *out){
    const double *q=g+12,*F=g+21;
    const double tols[6]={.062,.057,.047,.043,.044,.022};
    const double strengths[3]={360,189,54};
    double sl=sqrt(len);
    int dim[3]={nx,ny,nz};
    for(int i=0;i<n;i++){
        const double *v=angles+3*i;
        double u[9],a[9],d[9],y[9],z[9],axis[9],links[9];
        rot(q,v[0],u);rot(q+3,v[1],a);rot(q+6,v[2],d);
        prod(u,a,y);prod(y,d,z);
        mv(u,g+3,links);mv(y,g+6,links+3);mv(z,g+9,links+6);
        for(int j=0;j<3;j++)axis[j]=q[j];
        mv(u,q+3,axis+3);mv(y,q+6,axis+6);
        double P[12];for(int j=0;j<3;j++)P[j]=g[j];
        int pass=1;
        for(int k=0;k<3;k++){
            double mid[3];
            for(int j=0;j<3;j++){
                int r=3*k+j;
                P[r+3]=P[r]+len*links[r];
                mid[j]=.5*(P[r]+P[r+3]);
            }
            if(!clear(mid,sl*tols[k*2],h,nf)||!clear(P+3*(k+1),sl*tols[k*2+1],h,nf)){
                pass=0;break;
            }
        }
        if(!pass)continue;
        double factor=1;
        for(int k=0;k<3;k++){
            double lever[3];
            for(int j=0;j<3;j++)lever[j]=(P[j+9]-P[j+3*k])/len;
            double tq=cross3(lever,F,axis+3*k)*650/strengths[k];
            if(tq>factor)factor=tq;
        }
        double pos[3]={P[9]-P[0],-P[10],P[2]-P[11]};
        int lo[3],hi[3];double B[3],S[3];
        for(int j=0;j<3;j++){
            double g0=spec[j],dx=spec[j+3],r=spec[j+6];
            lo[j]=(int)ceil((pos[j]-r-g0)/dx);
            hi[j]=(int)floor((pos[j]+r-g0)/dx);
            if(lo[j]<0)lo[j]=0;if(hi[j]>=dim[j])hi[j]=dim[j]-1;
            B[j]=(g0-pos[j])/r;S[j]=dx/r;
        }
        for(int l=lo[2];l<=hi[2];l++){
            double H=B[2]+l*S[2];
            for(int k=lo[1];k<=hi[1];k++){
                double Y=B[1]+k*S[1],u0=1-H*H-Y*Y;
                if(u0<=0)continue;
                double *a0=out+(l*ny+k)*nx;
                for(int j=lo[0];j<=hi[0];j++){
                    double X=B[0]+j*S[0],delta=u0-X*X;
                    double value=delta>0?delta*delta/factor:0;
                    if(value>a0[j])a0[j]=value;
                }
            }
        }
    }
}