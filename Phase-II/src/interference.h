/* CC: two recipient pools, target credits already applied. In-place reduction stops at one per guild. */
   LOCK;
   for(int span=CAP/2;span>0;span>>=1){
       TEAM(2*span){
          int j=(ii/span)*CAP+ii%span;
          XF[j]+=XF[j+span]; XS[j]+=XS[j+span]; XP[j]+=XP[j+span];
       }
       LOCK;
   }
   TEAM(PRED){
      int kind=ii/CAP;
      int to=1-kind;
      int here=(int)nn[kind],there=(int)nn[to];
      R ratio=alpha[2*w];
      R incoming=(here?ratio*XF[to*CAP]:0.);
      R receivedSmall=(here?ratio*XS[to*CAP]:0.);
      if(ii%CAP==0){
         R *out=market+((long long)z*2+kind)*7;
         out[0]=XF[kind*CAP];out[1]=XS[kind*CAP];out[2]=XP[kind*CAP];
         out[3]=there?ratio*XF[kind*CAP]:0.;
         out[4]=incoming;out[5]=receivedSmall;out[6]=here;
      }
      if(ii%CAP<here){
         R *a=report+((long long)z*PRED+ii)*ITEMS;
         R fraction=1./here;
         if(alpha[2*w+1]>.5){
            /* The entire local, per-turnover dividend is claimed by one random recipient.
               Separate counter from hunting, prey identity and breeding. */
            Stream zeta=stream(presskeys+2*w,z%DEM,pressgen,0xfffffbb0u+kind);
            int lucky=draw(blocks(zeta,3110u).c,here);
            fraction=(ii%CAP==lucky?1.:0.);
         }
         R receive=fraction*incoming;
         R small=fraction*receivedSmall;
         a[36]+=receive;a[23]+=small;
         A[ii]+=receive;C[ii]+=small;
      }
   }
