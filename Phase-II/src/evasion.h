/* CH. Excess repeatability of two offered escape responses. This kernel is
 * a read-only ledger. In particular, the no-strike votes cannot fund births.
 * One block per (history, region, prey guild). */
#define CH_N 12
ENTRY void ch_stats(const R *genes,const U *pop,const R *f,const R *bill,const U *weight,
                    const R *pars,R *stats,int groups){
 BLOCKLOOP(groups){
   const int patch=z/2,g=z%2,n=pop[4*patch+2+g];
   const R *p=pars+NP*(patch/DEM);
   COMMON R parts[CH_N][PRED];
   TEAM(PRED){
     for(int j=0;j<CH_N;++j)parts[j][ii]=0.;
     if(ii<n){
        long long m=(long long)patch*SPACE+PRED*(1+g)+ii;
        R v=genes[m*NG+5],obs=(R)weight[m];
        const R *row=f+((long long)patch*PREY+g*PRED+ii)*HT;
        R food=row[7]/row[6],T=bill[BILL*patch+15];
        R cold=pos((3.-T)/22.),heat=pos((T-25.)/12.);
        R drag=.23*sq(cold)*POW(row[0]/1800.,-.18)+.12*sq(heat)*POW(row[0]/1800.,.18);
        R rate=(1.-.010)*(.04+4.35*food/(.92+food))*EX(-drag*p[C_THERMO]);
        R ref=(R)qweight(rate);
        // Uniform draws are centred at (j+1/2)/2^23. draw(word,n) is floor(n U).
        R actual=-FLOOR(.5-8388608.*ABS(v))/8388608.;
        if(v<0.)actual=-actual;
        R count=FLOOR((-4294967296.*ii)/n)-FLOOR((-4294967296.*(ii+1))/n);
        parts[0][ii]=1.;parts[1][ii]=v;parts[2][ii]=v*v;
        parts[3][ii]=obs;parts[4][ii]=obs*v;
        parts[5][ii]=ref;parts[6][ii]=ref*v;
        parts[7][ii]=row[2];parts[8][ii]=row[2]*v;
        parts[9][ii]=count*actual/4294967296.;
        parts[10][ii]=(obs>ref||ref<=0.||ABS(v)>1.||((row[2]==0.)&&(ref!=obs)))?1.:0.;
        parts[11][ii]=count/4294967296.;
     }
   }
   LOCK;
   for(int span=CAP;span>0;span>>=1){
     TEAM(span){
       for(int j=0;j<CH_N;++j)parts[j][ii]+=parts[j][ii+span];
     }
     LOCK;
   }
   TEAMLEAD{for(int j=0;j<CH_N;++j)stats[(long long)z*CH_N+j]=parts[j][0];}
 }
}
ENTRY void ch_other(R *pool,R *cache,int n){
 LOOP(n){
   R *row=pool+((long long)(i/CAP)*SPACE+CAP+i%CAP)*NG;
   R *scratch=cache+(long long)i*3;
   for(int q=0;q<3;++q){
     int j=q<2?19+q:24;
     R y=row[j];row[j]=scratch[q];scratch[q]=y;
   }
 }
}
