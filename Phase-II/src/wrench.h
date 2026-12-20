/* BS. Strict force-closure threshold for reflection-symmetric point pairs. */
typedef struct {R x,y,z;} Ray;
INLINE Ray ray(R x,R y,const R* a){
   Ray w={x,y,x*a[2]-y*a[0]};return w;
}
INLINE int contribute(R s,const R *a,const R *n,Ray *d){
   R x=n[0],z=n[2],q=x*x+z*z;
   if(s*s>q){
      d[0]=ray(1.,0.,a);d[1]=ray(0.,1.,a);
      d[2]=ray(-1.,0.,a);d[3]=ray(0.,-1.,a);
      return 4;
   }
   R b=SQ(high(0.,q-s*s));
   R scale=1./high(q,1.e-25);
   d[0]=ray((x*b+z*s)*scale,(z*b-x*s)*scale,a);
   d[1]=ray((x*b-z*s)*scale,(z*b+x*s)*scale,a);
   return 2;
}
INLINE Ray raycross(Ray a,Ray b){
   Ray c={a.y*b.z-b.y*a.z,a.z*b.x-b.z*a.x,a.x*b.y-b.x*a.y};
   return c;
}
INLINE R raydot(Ray a,Ray b){return a.x*b.x+a.y*b.y+a.z*b.z;}
INLINE int positive(int count,const R *r0,const R *n,R s,R ratio,R tol){
   Ray f[12];int m=0;
   for(int j=0;j<count;++j){
      R t=(j==2)?ratio*s/SQ((1.-s)*(1.+s)+sq(ratio*s)):s;
      m+=contribute(t,r0+3*j,n+3*j,f+m);
   }
   int rank=0;
   for(int i=0;i<m-1;++i)for(int j=i+1;j<m;++j){
       Ray a=raycross(f[i],f[j]);
       R q=raydot(a,a);
       if(q<1.e-22)continue;
       R z=tol*SQ(q);
       int plus=0,minus=0;
       for(int k=0;k<m;++k)if(k!=i&&k!=j){
          R x=raydot(a,f[k]);
          plus|=x>z;minus|=x< -z;
          if(plus&&minus)break;
       }
       if(!plus||!minus)return 0;
       rank=1;
   }
   return rank;
}
ENTRY void pressure_bound(const R *xyz,const R *unit,const R *pars,R *out,int n){
 LOOP(n){
    const R *x=xyz+9*i;const R *a=unit+9*i;
    int m=(int)pars[0],steps=(int)pars[1];
    R small=0.,large=1.;
    for(int j=0;j<steps;++j){
        R u=(large+small)/2.;
        if(positive(m,x,a,u,pars[2],pars[3]))large=u;
        else small=u;
    }
    out[2*i]=small;out[2*i+1]=large;
 }
}
