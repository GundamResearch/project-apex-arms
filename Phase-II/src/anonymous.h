/* CJ. These reductions are after the entire encounter window.
 * They do not alter behaviour or the model's ledger. */
#define CJ_PLAYER 18
#define CJ_PREY 7
#define CJ_COND 14
ENTRY void cj_scores(const U *pop,const R *y0,const int *victim,const int *direction,
                     const R *claim,const R *flags,const R *forage,const R *info,
                     const U *weights,const R *p,R *scores,R *strikes,int groups){
 BLOCKLOOP(groups){
   COMMON R a[CJ_PLAYER][PRED];
   const U *nn=pop+z*4;
   const R herd=p[(z/DEM)*NP+C_HERD];
   TEAM(PRED){
      for(int k=0;k<CJ_PLAYER;k++)a[k][ii]=0.;
      if(ii%CAP<(int)nn[ii/CAP]){
        const R *r0=y0+((long long)z*PRED+ii)*ITEMS;
        const R *armed=info+((long long)z*PRED+ii)*POST;
        a[0][ii]=1.;      a[1][ii]=r0[0];  a[2][ii]=r0[15];
        a[3][ii]=r0[19];  a[4][ii]=r0[20]; a[5][ii]=r0[3];
        a[6][ii]=r0[5];   a[7][ii]=r0[6];  a[8][ii]=r0[36];
        a[9][ii]=r0[37];  a[10][ii]=r0[29];a[11][ii]=r0[30];
        a[12][ii]=r0[31]; a[13][ii]=r0[7]; a[14][ii]=r0[8]+r0[9];
        a[15][ii]=armed[8];a[16][ii]=armed[9];a[17][ii]=(R)weights[z*SPACE+ii];
      }
   }
   LOCK;
   for(int span=CAP/2;span>0;span>>=1){
     TEAM(2*span){
       int i=(ii/span)*CAP+ii%span;
       for(int k=0;k<CJ_PLAYER;k++)a[k][i]+=a[k][i+span];
     }
     LOCK;
   }
   TEAM(2){
     R *v=scores+((long long)z*2+ii)*CJ_PLAYER;
     for(int k=0;k<CJ_PLAYER;++k)v[k]=a[k][ii*CAP];
   }
   LOCK;
   TEAM(PRED){
      for(int k=0;k<2*CJ_PREY;++k)a[k][ii]=0.;
      if(ii%CAP<(int)nn[ii/CAP]){
        for(int t=0;t<TURNS;t++){
          long long r=((long long)z*TURNS+t)*PRED+ii;
          int hit=victim[r];
          if(hit<0)continue;
          int mark=(direction[r]==1?0:1),j=(hit/PRED)*CJ_PREY;
          R shifted=(nn[1-ii/CAP]?pos(flags[r]):0.);
          a[j+mark][ii]+=1.;
          a[j+2+mark][ii]+=claim[r]+shifted;
          a[j+4+mark][ii]+=ii<CAP?claim[r]:shifted;
        }
      }
      for(int g=0;g<2;++g)if(ii<(int)nn[2+g]){
        R surv=forage[((long long)z*PREY+g*PRED+ii)*HT+1];
        a[g*CJ_PREY+6][ii]=herd*(.99-surv);
      }
   }
   LOCK;
   for(int span=CAP;span>0;span>>=1){
     TEAM(span){
       for(int k=0;k<2*CJ_PREY;k++)a[k][ii]+=a[k][ii+span];
     }
     LOCK;
   }
   TEAM(2*CJ_PREY){strikes[(long long)z*(2*CJ_PREY)+ii]=a[ii][0];}
 }
}
INLINE R cj_unique(R A,R B,R P,R M,R herd){
    return -.99*herd*expm1(P*log1p(-A/herd)+M*log1p(-B/herd));
}
INLINE void cj_fee(R A,R B,R P,R M,R herd,const R *quad,R *a,R *b){
    R peak=(P*A+M*B)/herd;
    int n=(int)(.5*peak)+1;
    R c=0.,d=0.;
    for(int step=0;step<n;step++)for(int i=0;i<8;++i){
       R v=(quad[i]+step)/(n*herd);
       R x=v*A,y=v*B;
       R joint=quad[8+i]*EX(P*log1p(-x)+M*log1p(-y));
       c+=joint/(1.-x);d+=joint/(1.-y);
    }
    *a=P>0?.99*A*c/n:0.;
    *b=M>0?.99*B*d/n:0.;
}
ENTRY void cj_settle(const U *pop,const R *genes,const R *p,const R *strikes,const R *quad,R *settled,int groups){
 BLOCKLOOP(groups){
   COMMON R a[CJ_COND][PRED];
   int patch=z/2,g=z%2,n=pop[4*patch+2+g];
   R herd=p[NP*(patch/DEM)+C_HERD];
   const R *u=strikes+(long long)z*CJ_PREY;
   R P=u[0],M=u[1];
   TEAM(PRED){
     R v=0.,prob=0.;
     if(ii<n){
        long long i=(long long)patch*SPACE+PRED*(1+g)+ii;
        R ideal=genes[i*NG+5];
        v=-FLOOR(.5-8388608.*ABS(ideal))/8388608.;
        if(ideal<0.)v=-v;
        prob=(FLOOR((-4294967296.*ii)/n)-FLOOR((-4294967296.*(ii+1))/n))/4294967296.;
     }
     a[0][ii]=v*prob;a[1][ii]=v*v*prob;a[2][ii]=v;a[3][ii]=prob;
   }
   LOCK;
   for(int span=CAP;span;span>>=1){
     TEAM(span){a[0][ii]+=a[0][ii+span];a[1][ii]+=a[1][ii+span];}
     LOCK;
   }
   R mu=a[0][0],V=a[1][0]-sq(mu);
   LOCK;
   TEAM(PRED){
      R v=a[2][ii],prob=a[3][ii];
      for(int k=0;k<CJ_COND;++k)a[k][ii]=0.;
      if(ii<n){
          R A=mu>-1.?prob*(1.+v)/(1.+mu):0.;
          R B=mu<1.?prob*(1.-v)/(1.-mu):0.;
          R x,y,c,d;
          cj_fee(A,B,P,M,herd,quad,&x,&y);
          cj_fee(prob,prob,P,M,herd,quad,&c,&d);
          a[0][ii]=cj_unique(A,B,P,M,herd);
          a[1][ii]=cj_unique(prob,prob,P,M,herd);
          a[2][ii]=x;a[3][ii]=y;a[4][ii]=c;a[5][ii]=d;
          a[6][ii]=A;a[7][ii]=B;
      }
   }
   LOCK;
   for(int span=CAP;span;span>>=1){
     TEAM(span){for(int k=0;k<8;++k)a[k][ii]+=a[k][ii+span];}
     LOCK;
   }
   TEAMLEAD{
      R *s=settled+(long long)z*CJ_COND;
      for(int k=0;k<8;++k)s[k]=a[k][0];
      s[8]=a[2][0]*u[2]+a[3][0]*u[3];s[9]=a[4][0]*u[2]+a[5][0]*u[3];
      s[10]=a[2][0]*u[4]+a[3][0]*u[5];s[11]=a[4][0]*u[4]+a[5][0]*u[5];
      s[12]=mu;s[13]=V;
   }
 }
}
