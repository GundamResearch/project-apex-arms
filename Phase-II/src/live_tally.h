/* Count actual paid paths before each birth step. No effect on selection. */
ENTRY void count_cm(const U *pop,const R *report,R *dst,int groups){
 BLOCKLOOP(groups){
   int w=z/2,k=z%2;
   COMMON R tmp[20][CAP];
   TEAM(CAP){
     R r[20]={0};
     for(int d=0;d<DEM;d++){
       int region=w*DEM+d;
       if(ii>=pop[4*region+k])continue;
       const R *y=report+((long long)region*PRED+CAP*k+ii)*ITEMS;
       r[0]+=1.;r[1]+=y[0];r[2]+=y[3];r[3]+=y[4];r[4]+=y[5];
       r[5]+=y[6];r[6]+=y[7];r[7]+=y[17];r[8]+=y[2];r[9]+=y[15];
       r[10]+=y[21];r[11]+=y[22];r[12]+=y[19];r[13]+=y[20];
       r[14]+=y[14];r[15]+=y[13];r[16]+=y[8];r[17]+=y[36];
       r[18]+=y[29];r[19]+=y[33];
     }
     for(int j=0;j<20;j++)tmp[j][ii]=r[j];
   }
   LOCK;
   for(int span=CAP/2;span>0;span/=2){
     TEAM(span){for(int j=0;j<20;j++)tmp[j][ii]+=tmp[j][ii+span];}
     LOCK;
   }
   TEAMLEAD{for(int j=0;j<20;j++)dst[(long long)z*20+j]=tmp[j][0];}
 }
}