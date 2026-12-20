/* BN. Exact conditional transmission and lineage reweighting.
 * Founder location is not a permanent label. A source is the deme producing a birth.
 * Birth tapes and observed reproduction are not resampled for these summaries.
 */
INLINE double quantile_level(U x,U total){
  unsigned long long v=((unsigned long long)x)<<32;
  return ((double)((v+total-1)/total))/4294967296.;
}
ENTRY void allele_probability(const U *pop,const U *cdf,const U *fert,const R *pars,
                             R *chance,int n){
 LOOP(n){
    int patch=i/CAP,j=i%CAP;
    const U *sum=cdf+patch*SPACE;
    int neutral=pars[(patch/DEM)*NP+C_NEUTRAL]>.5;
    U m=pop[4*patch],total=neutral?m:fert[4*patch];
    double p=0.;
    if(j<(int)m&&total>0u){
        U below=neutral?(U)j:(j==0?0u:sum[j-1]);
        U current=neutral?(U)(j+1):sum[j];
        p=quantile_level(current,total)-quantile_level(below,total);
    }
    chance[i]=p;
 }
}
#define TX_CHANNELS 6
ENTRY void transmission(const R *old,const U *pop,const R *fresh,const U *kids,const U *origins,
         const R *prob,const R *allele,const R *shock,R *out, int n){
 LOOP(n){
    int gene=i%NG,w=i/NG;
    R A=0.,B=0.,C1=0.,D=0.,E=0.,F=0.;
    U P=0u,Q=0u;
    for(int r0=0;r0<DEM;++r0){
       int z=w*DEM+r0;
       int a=pop[4*z],b=kids[4*z];
       int arrivals=origins[z];
       R sum=0.,expectation=0.;
       for(int j=0;j<a;++j){
          R x=old[((long long)z*SPACE+j)*NG+gene];
          sum+=x;
          expectation+=x*prob[z*CAP+j];
       }
       P+=a;Q+=b;
       A+=sum;
       if(arrivals){
          B+=sum*arrivals/(R)a;
          C1+=expectation*arrivals;
       }
       for(int j=0;j<b;++j){
          long long index=((long long)z*CAP+j)*NG+gene;
          D+=allele[index];E+=shock[index];
          F+=fresh[((long long)z*SPACE+j)*NG+gene];
       }
    }
    R *v=out+(long long)i*TX_CHANNELS;
    v[0]=P==0u?0.:A/P;
    v[1]=Q==0u?0.:B/Q;
    v[2]=Q==0u?0.:C1/Q;
    v[3]=Q==0u?0.:D/Q;
    v[4]=Q==0u?0.:E/Q;
    v[5]=Q==0u?0.:F/Q;
 }
}
