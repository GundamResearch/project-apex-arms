// Training-only three-lumen metatarsal family. FP64, row support and continuum wall lower bounds.
// Each thread evaluates a row. 91 rows fit into a 128-lane block. All pixel coordinates use centres.
#define U 45
#define M 91
#define A 34.0
#define Z 20
#define C 18
__device__ double lp(double v,int p) {
    v=fabs(v);
    return p==0?v*v:(p==1?v*v*v:v*v*v*v);
}
extern "C" __global__ void analyse(const double* G,const double* P,const double* N,int np,int nn,
    const double* target,double* result,short* ends) {
    const int j=threadIdx.x,i=blockIdx.x;
    const double* g=G+i*8;
    const double cosine=cos(g[1]),sine=sin(g[1]),b=A*g[0],t=g[3];
    const int p=(int)g[2];
    const double cap=lp(1.-t,p),w1=g[4],w2=g[5],u1=g[6],u2=g[7];
    double sum[Z]={0.};
    int left=999,right=-999,yy=j-U;
    int l[4]={999,999,999,999},r[4]={-999,-999,-999,-999};
    if(j<M) {
       for(int xx=-U;xx<=U;xx++) {
          double u=xx*cosine-yy*sine,v=xx*sine+yy*cosine;
          double norm=lp(u/A,p)+lp(v/b,p);
          if(norm>1.)continue;
          left=min(left,xx);right=max(right,xx);
          int which=0;
          if(norm<cap){
             if(u<u1-.5*w1)which=1;
             else if(u>u1+.5*w1&&u<u2-.5*w2)which=2;
             else if(u>u2+.5*w2)which=3;
          }
          l[which]=min(l[which],xx);r[which]=max(r[which],xx);
          sum[3*which]+=1.;sum[3*which+1]+=xx;sum[3*which+2]+=yy;
          if(which==0){sum[12]+=xx*xx;sum[13]+=xx*yy;sum[14]+=yy*yy;}
       }
       ends[(i*M+j)*2]=(short)left;
       ends[(i*M+j)*2+1]=(short)right;
    }
    if(left<=right){
       sum[15]=right;sum[16]=-left;sum[17]=yy;sum[18]=-yy;
    }
    // The outside envelope and each of the three holes are convex before rasterization.
    // Four-neighbour components equal the number of occupied rows minus adjacent row overlaps.
    // A point touching only at a corner is disconnected.
    l[0]=left;r[0]=right;
    __shared__ int runs[4][128][2], starts[128];
    #pragma unroll
    for(int h=0;h<4;h++){runs[h][j][0]=l[h];runs[h][j][1]=r[h];}
    __syncthreads();
    int ns=0;
    for(int h=0;h<4;h++)if(l[h]<=r[h]&&(j==0||r[h]<runs[h][j-1][0]||l[h]>runs[h][j-1][1]))ns++;
    starts[j]=ns;
    __shared__ double q[Z][128],meta[3];
    #pragma unroll
    for (int k=0;k<19;k++)q[k][j]=sum[k];
    __syncthreads();
    for(int d=64;d>0;d>>=1){
       if(j<d){
        #pragma unroll
        for(int k=0;k<15;k++)q[k][j]+=q[k][j+d];
        starts[j]+=starts[j+d];
        #pragma unroll
        for(int k=15;k<19;k++)q[k][j]=fmax(q[k][j],q[k][j+d]);
       }
       __syncthreads();
    }
    if(j==0){meta[0]=q[1][0]/q[0][0];meta[1]=q[2][0]/q[0][0];meta[2]=sqrt(.01755/q[0][0]);}
    __syncthreads();
    double cx=meta[0],cy=meta[1],pitch=meta[2],rad=0.,vp=-999.,vn=999.;
    if(left<=right) {
        double rx=fmax(fabs(left-cx),fabs(right-cx))+.5;
        double ry=fabs(yy-cy)+.5;
        rad=rx*rx+ry*ry;
        vp=(right-cx+.5)*sine+(yy-cy+.5)*cosine;
        vn=(left-cx-.5)*sine+(yy-cy-.5)*cosine;
    }
    __syncthreads();
    q[19][j]=rad;
    // vp and vn are only needed at the physical extreme. Use their block-wide reductions.
    __shared__ double ub[128],lb[128];
    ub[j]=vp;lb[j]=vn;
    __syncthreads();
    for(int d=64;d>0;d>>=1){
       if(j<d){
           q[19][j]=fmax(q[19][j],q[19][j+d]);
           ub[j]=fmax(ub[j],ub[j+d]);lb[j]=fmin(lb[j],lb[j+d]);
       }
       __syncthreads();
    }
    if(j!=0)return;
    double* out=result+i*C;
    double thick=(fmin(b*t,fmin(w1,w2))-1.4142135623730951)*pitch;
    double width=(q[15][0]+q[16][0]+1.)*pitch,depth=(q[17][0]+q[18][0]+1.)*pitch;
    double corner=sqrt(q[19][0])*pitch;
    double worst=0.,smallest=1.e10;
    for(int u=0;u<3;u++) {
        int k=3+u*3;
        double n=q[k][0],x=(q[k+1][0]/fmax(n,1.)-cx)*pitch-target[3*u],y=(q[k+2][0]/fmax(n,1.)-cy)*pitch-target[3*u+1];
        smallest=fmin(smallest,n*pitch*pitch/target[3*u+2]);
        worst=fmax(worst,sqrt(x*x+y*y));
    }
    double post=9.,ant=9.;
    for(int k=0;k<np;k++)post=fmin(post,(P[k*2]*sine+P[k*2+1]*cosine)-ub[0]*pitch);
    for(int k=0;k<nn;k++)ant=fmin(ant,lb[0]*pitch-(N[k*2]*sine+N[k*2+1]*cosine));
    double n=q[0][0],sxx=q[12][0]-n*cx*cx,sxy=q[13][0]-n*cx*cy,syy=q[14][0]-n*cy*cy;
    double inv=1./((sxx*syy-sxy*sxy)*pitch*pitch*pitch);
    double span=fmax(fmax(width/.18,depth/.175),corner/target[9]);
    out[0]=n;out[1]=cx;out[2]=cy;out[3]=pitch;
    out[4]=thick;out[5]=width;out[6]=depth;out[7]=corner;
    out[8]=span;out[9]=worst;out[10]=smallest;
    out[11]=post;out[12]=ant;
    // Positive Mx multiplies y, positive My multiplies -x. B = sum([y,-x]^T[y,-x]).
    out[13]=sxx*inv;out[14]=sxy*inv;out[15]=syy*inv;
    out[16]=(starts[0]==4&&span<=1.30&&thick>=.015&&worst<=.03&&smallest>=1.0&&post>0.&&ant>0.);
    out[17]=1./(n*pitch*pitch);
}
extern "C" __global__ void stress(const int* ids,const double* meta,const short* ends,const double* cloud,
                                  int n,double* out){
    const int id=ids[blockIdx.x],j=threadIdx.x;
    const double* a=meta+id*C;
    __shared__ double Y[M],l[M],r[M],peak[128];
    if(j<M){
        int k=2*(M*id+j);
        l[j]=ends[k]-a[1];r[j]=ends[k+1]-a[1];Y[j]=j-U-a[2];
    }
    __syncthreads();
    double best=0.;
    // The symmetric load hull already contains both signs.
    for(int k=j;k<n;k+=128){
        const double F=cloud[k*3],m=cloud[k*3+1],w=cloud[k*3+2];
        double b=m*a[13]+w*a[14],c=m*a[14]+w*a[15],hi=-1.e60;
        for(int u=0;u<M;u++)if(l[u]<=r[u])hi=fmax(hi,b*Y[u]-c*(c>0?l[u]:r[u]));
        best=fmax(best,F*a[17]+hi);
    }
    peak[j]=best;
    __syncthreads();
    for(int d=64;d>0;d>>=1){
        if(j<d)peak[j]=fmax(peak[j],peak[j+d]);
        __syncthreads();
    }
    if(j==0)out[blockIdx.x]=peak[0]*1.e-6;
}
