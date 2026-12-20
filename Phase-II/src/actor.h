/* One adult in a fixed community. No above-baseline draw can enter reproduction.
 * C_ASSORT is a private experiment index. Zero means no treatment.
 * Prefix and source operations count grid points strictly below each threshold.
 */
#define GP 8388608
#ifdef __CUDACC__
#define SEAT_NEXT return
#else
#define SEAT_NEXT continue
#endif
INLINE double midpoint_share(double bound0,double total){
 if(total==0.||bound0<=0.)return 0.;
 if(bound0>=total)return 1.;
 int lo=0,hi=GP;
 while(lo<hi){
    int m=(lo+hi)/2;
    if(((m+.5)/GP)*total<bound0)lo=m+1;
    else hi=m;
 }
 return (double)lo/GP;
}
ENTRY void choose_seat(const U *seeds,const U *pop,int gen,int *slot,int n){
 LOOP(n){
    Stream s=stream(seeds+2*i,0xffffff8bu,gen,0xffffff8cu);
    const U *p=pop+4*DEM*i;
    int m=0;
    for(int a=0;a<DEM;++a)m+=p[4*a];
    int x=draw(blocks(s,9111).a,m);
    slot[i]=-1;
    for(int a=0;a<DEM;++a){
       if(x<(int)p[4*a]){slot[i]=a*CAP+x;break;}
       x-=p[4*a];
    }
 }
}
ENTRY void rewrite_seat(const int *slot,const R *baseline,R *pool,const U *pop,R *cfg,
              const R *definition,const R *founder,int n){
 LOOP(n){
   int at=slot[i],w=i;
   R *q=cfg+NP*w;
   if(at<0){q[C_ASSORT]=0.;SEAT_NEXT;}
   int z=i*DEM+at/CAP,j=at%CAP;
   q[C_ASSORT]=(R)(at+1);
   R *a=q+NP*n;
   for(int k=0;k<NP;++k)a[k]=q[k];
   // Policy effect is confined to the focal agent via the per-agent pointer.
   a[C_MINDCOST]*=definition[1];
   a[C_SOCIAL]*=definition[2];
   a[C_LEARNING]*=definition[3];
   a[C_FAKE]=definition[4];
   long long u=((long long)z*SPACE+j)*NG;
   R *g=pool+u;
   const R *initial=baseline+u;
   for(int k=0;k<NG;++k)g[k]=(definition[0]>0.?founder[k]:initial[k]);
   g[19]=clip(g[19]+definition[5]);
   for(int k=19;k<=24;++k)if(definition[k-19+6]>-9.)g[k]=definition[k-19+6];
 }
}
/* Reconstitute herbivore genomes in just this patch without changing any abundance. */
ENTRY void reset_plants(const int *slot,const R *baseline,R *pool,const U *pop,
              const R *herbs,int mask,int n){
 LOOP(n){
    int w=i/PREY,k=i%PREY;
    if(slot[w]<0)SEAT_NEXT;
    int z=w*DEM+slot[w]/CAP;
    int g=k/(2*CAP),j=k%(2*CAP);
    if(j>=(int)pop[4*z+2+g])SEAT_NEXT;
    long long u=((long long)z*SPACE+PRED+k)*NG;
    for(int q=0;q<HQ;++q){
       int change=mask&(q==0?1:2);
       pool[u+q]=change?herbs[HQ*g+q]:baseline[u+q];
    }
 }
}
INLINE R parental_share(int w,int origin,int j,const U *cdf,const U *fertility,
                         const R *mig,R *r){
 long long y=(long long)origin*SPACE+j;
 U total=fertility[origin*4];
 R p=0.;
 if(total>0)p=quantile_level(cdf[y],total)-quantile_level(j?cdf[y-1]:0,total);
 R exact=0.,continuous=0.;
 const R *path=mig+w*DEM*DEM;
 for(int d=0;d<DEM;++d){
   R sum=0.,a=0.,b=0.;
   for(int l=0;l<DEM;++l){
      int z=w*DEM+l;
      if(z==origin)a=sum;
      sum+=path[l*DEM+d]*fertility[z*4];
      if(z==origin)b=sum;
   }
   R prob=1.-EX(-sum/(SCALE_Q*CAP));
   R odds=midpoint_share(b,sum)-midpoint_share(a,sum);
   exact+=CAP*midpoint_share(prob,1.)*odds;
   if(sum>0.)continuous+=CAP*prob*(b-a)/sum;
 }
 r[0]=p;r[1]=exact;r[2]=continuous;
 return p*exact;
}
ENTRY void read_seat(const int *slot,const R *pool,const U *pop,const R *road,
           const U *cdf,const U *fert,const R *report,const R *bill,R *answer,int n){
 LOOP(n){
    R *v=answer+(long long)i*SEATWIDTH;
    for(int k=0;k<SEATWIDTH;++k)v[k]=0.;
    int at=slot[i];
    if(at<0)SEAT_NEXT;
    int j=at%CAP,z=i*DEM+at/CAP;
    const R *r=report+((long long)z*PRED+j)*ITEMS;
    const R *p=pool+((long long)z*SPACE+j)*NG;
    v[0]=1.;
    v[1]=parental_share(i,z,j,cdf,fert,road,v+2);
    v[5]=at/CAP;v[6]=j;
    for(int k=0;k<4;++k)v[7+k]=pop[z*4+k];
    v[11]=p[19];v[12]=p[20];v[13]=p[24];
    for(int k=0;k<ITEMS;++k)v[14+k]=r[k];
    int other=j^1;
    if(other<(int)pop[z*4]){
       const R *a=report+((long long)z*PRED+other)*ITEMS;
       v[52]=1.;v[53]=a[31];v[54]=a[36]+a[37];
       v[55]=a[5];v[56]=a[15];
    }
    v[57]=bill[z*BILL+4];
    v[58]=bill[z*BILL+5];
    v[59]=bill[z*BILL+8];
    for(int g=0;g<4;++g)v[60+g]=(R)fert[z*4+g]/SCALE_Q;
 }
}
