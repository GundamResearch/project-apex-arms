/* Consumer-resource accounting. Herbivore cohorts, predation tickets, scavenging. */
#define SUM3(A,B,C) { LOCK; for(int span=CAP;span>0;span>>=1){TEAM(span){(A)[ii]+=(A)[ii+span];(B)[ii]+=(B)[ii+span];(C)[ii]+=(C)[ii+span];} LOCK;} }
ENTRY void account(const R *genome,const U *pop,const R *e0,const R *pars,
   const U *hits,const int *victim,const R *claim,R *report,R *forage,
   U *weight,R *bill,int patches){
 BLOCKLOOP(patches){
   COMMON R A[PRED],B[PRED],C[PRED],credit[PREY];
   const int w=z/DEM;
   const R *p=pars+w*NP;
   const R *e=e0+z*NE;
   const U *nn=pop+4*z;
   Habitat h=terrain(e,p);
   const R *herbs=genome+(long long)(z*SPACE+PRED)*NG;
   R *temp=forage+(long long)z*PREY*HT;
   U *votes=weight+SPACE*z;
   const R herd=p[C_HERD],background=.010;
   TEAM(PRED){
     R x0=0.,x1=0.,loss=0.;
     for(int s=0;s<2;++s){
       int g=s*PRED+ii;
       R *out=temp+g*HT;
       if(ii<(int)nn[2+s]){
          Herb v=herbivore(herbs+g*NG,h,p);
          x0+=v.vegetation0;x1+=v.vegetation1;
          U k=hits[PREY*z+g];
          // Expected count of distinct victims if k strikes hit exchangeable
          // individuals in a group of size herd. Background mortality occurs first.
          R live=(k==0?1.:POW(1.-1./herd,(R)k));
          credit[g]=(k==0?0.:(1.-background)*herd*(1.-live)/k);
          R survival=(1.-background)*live;
          R removed=herd*(1.-survival)*v.mass;
          loss+=removed;
          out[0]=v.mass;out[1]=survival;out[2]=k;out[3]=removed;
          out[4]=v.vegetation0;out[5]=v.vegetation1;out[6]=v.need;
       }else{
          for(int j=0;j<HT;++j)out[j]=0.;
          credit[g]=0.;
          votes[PRED+g]=0;
       }
     }
     A[ii]=x0;B[ii]=x1;C[ii]=loss;
   }
   SUM3(A,B,C)
   R grass=PRED*.90*h.plants0;
   R woody=PRED*1.75*h.plants1;
   R gm=grass/(.14*PRED+A[0]),wm=woody/(.14*PRED+B[0]);
   R loss=C[0];
   R *y=bill+BILL*z;
   TEAMLEAD{
      y[0]=grass;y[1]=woody;y[2]=gm*A[0];y[3]=wm*B[0];y[4]=loss;
      y[5]=.62*loss;
   }
   LOCK;
   TEAM(PRED){
      for(int s=0;s<2;++s)if(ii<(int)nn[2+s]){
         int k=s*PRED+ii;
         R *f=temp+k*HT;
         R diet=gm*f[4]+wm*f[5];
         R food=diet/f[6];
         R cold=pos((3.-h.meanT)/22.);
         R heat=pos((h.meanT-25.)/12.);
         R drag=.23*sq(cold)*POW(f[0]/1800.,-.18)+.12*sq(heat)*POW(f[0]/1800.,.18);
         R rate=f[1]*(.04+4.35*food/(.92+food))*EX(-drag*p[C_THERMO]);
         f[7]=diet;f[8]=rate;
         votes[PRED+k]=qweight(rate);
      }
      int k=ii/CAP;
      R paid=0.,want=0.,small=0.;
      if(ii%CAP<(int)nn[k]){
         R *d=report+((long long)z*PRED+ii)*ITEMS;
         for(int t=0;t<TURNS;++t){
             long long ix=((long long)z*TURNS+t)*PRED+ii;
             int m=victim[ix];
             if(m>=0){
                R u=claim[ix]*credit[m];paid+=u;
                if(m<PRED)small+=u;
             }
         }
         want=p[C_SCAV]*d[35]*d[29]/MEAT_MJ;
         if(p[C_ACCOUNT]>.5)want=p[C_SCAV]*d[35]*p[C_BID]*TURNS*p[C_DAYS]*POW(d[34]/M0,p[C_BID_EXP]);
         d[36]=paid;d[37]=want;d[23]=small;
      }else votes[ii]=0u;
      A[ii]=paid;B[ii]=want;C[ii]=small;
   }
   SUM3(A,B,C)
   R residue=.62*loss-A[0];
   // The inaccessible fraction represents spoilage and other consumers.
   R availability=low(1.,p[C_EXCESS]*.52*pos(residue)/high(1.e-8,B[0]+p[C_SINK]*PRED*22.*TURNS));
   TEAMLEAD{
     y[6]=A[0];y[7]=B[0];y[8]=availability*B[0];
     y[9]=residue-y[8];y[10]=C[0];y[11]=A[0]-C[0];
     y[12]=h.wood;y[13]=h.npp;y[14]=h.land;y[15]=h.meanT;
   }
   LOCK;
   TEAM(PRED){
      if(ii%CAP<(int)nn[ii/CAP]){
         R *d=report+((long long)z*PRED+ii)*ITEMS;
         d[37]*=availability;
         R taken=d[36]+d[37];
         R adequacy=taken*MEAT_MJ/d[29];
         R cost=p[C_HAZARD]*(d[8]+d[9])*24./TURNS+d[32]+d[28];
         R crowd=p[C_CROWD]*.12*(nn[0]+nn[1])/CAP;
         cost+=p[C_MATURATION]*LN(d[34]/M0);
         R rate=p[C_FECUND]*4.25*adequacy/(.85+adequacy)*EX(-cost-crowd);
         d[30]=adequacy;d[31]=rate;
         votes[ii]=qweight(rate);
      }
   }
 }
}
/* Prefix sums within patches are exact integers. Neutral resampling retains
 * census expectation while severing parent identity from relative output. */
ENTRY void prefix_life(const U *weight,const U *pop,U *cdf,U *fertility,int n){
 LOOP(n){
    int z=i/4,k=i%4;
    int off=z*SPACE+offset(k);
    U a=0;
    for(int j=0;j<(int)pop[i];++j){
       a+=weight[off+j];
       cdf[off+j]=a;
    }
    fertility[i]=a;
 }
}
INLINE int parent_id(U u,const U *cdf,int n,U total,int neutral){
 if(neutral)return draw(u,n);
 U t=high_product(u,total);
 int i=0,j=n;
 while(i<j){
    int mid=(i+j)/2;
    if(t<cdf[mid])j=mid;
    else i=mid+1;
 }
 return i;
}
/* One block per destination and guild. Reproduction occurs in the source
 * deme, before dispersal. No parental lookup on empty source demes. */
ENTRY void recruit(const R *genome,const U *pop,const R *pars,const U *keys,
     const R *recipe,const R *mig,const U *cdf,const U *fertility,
     R *next,U *babies,U *moved,int gen,int groups){
 BLOCKLOOP(groups){
    int loc=z/4,k=z%4,w=loc/DEM,d=loc%DEM;
    const R *p=pars+w*NP;
    const R *path=mig+w*DEM*DEM;
    int cap=census(k),off=offset(k);
    R sums[DEM];
    R sum=0.;
    for(int j=0;j<DEM;++j){
       int donor=(w*DEM+j)*4+k;
       sum+=path[j*DEM+d]*fertility[donor];
       sums[j]=sum;
    }
    R prob=1.-EX(-sum/(SCALE_Q*cap));
    COMMON U count,flow;
    TEAMLEAD{count=0u;flow=0u;}
    LOCK;
    TEAM(cap){
        Stream s=stream(keys+2*w,d,gen,off+ii);
        if(uniform(blocks(s,7001).a)<prob)ADDU(count);
    }
    LOCK;
    TEAMLEAD{babies[z]=count;}
    TEAM(cap){
       R *child=next+(long long)(loc*SPACE+off+ii)*NG;
       if(ii>=(int)count){
          // Gene values in inactive slots are never eligible for use.
          for(int j=0;j<NG;++j)child[j]=0.;
       }else{
          Stream s=stream(keys+2*w,d,gen,off+ii);
          Words a=blocks(s,7002);
          R u=uniform(a.a)*sum;
          int src=0;
          while(src<DEM-1&&u>=sums[src])++src;
          if(src!=d)ADDU(flow);
          int id=(w*DEM+src)*4+k;
          int go=(w*DEM+src)*SPACE+off;
          int nc=pop[id],neutral=p[C_NEUTRAL]>.5;
          int j0=parent_id(a.b,cdf+go,nc,fertility[id],neutral);
          int j1=parent_id(a.c,cdf+go,nc,fertility[id],neutral);
          const R *mate0=genome+(long long)(go+j0)*NG;
          const R *mate1=genome+(long long)(go+j1)*NG;
          const R *codes=recipe+((w*4+k)*NG)*4;
          U choose=uniform(blocks(s,7003).a)<p[C_LINKAGE]?0u:a.d;
          int end=k<2?NG:HQ;
          for(int j=0;j<end;j+=4){
             Words b=blocks(s,7020+j);
             for(int r0=0;r0<4&&r0+j<end;++r0){
                int a0=j+r0;
                const R *v=codes+4*a0;
                R x=((choose>>a0)&1u)?mate0[a0]:mate1[a0];
                if(v[3]>0.)x=reflect(x+p[C_MUT]*v[3]*words_at(b,r0),v[1],v[2]);
                child[a0]=x;
             }
          }
          for(int j=end;j<NG;++j)child[j]=0.;
       }
    }
    LOCK;
    TEAMLEAD{moved[z]=flow;}
 }
}