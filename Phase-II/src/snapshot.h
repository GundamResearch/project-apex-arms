/* Snapshot counts and unnormalized sums. No selection on persistence. */
#define PWIDTH (2*NG+ITEMS+10)
#define HWIDTH (2*HQ+HT+3)
#define NDATA (2*PWIDTH+2*HWIDTH+BILL)
ENTRY void snapshot(const R *pool,const U *pop,const R *report,const R *forage,
 const R *bill,const U *weight,const U *fertility,const U *moved,R *result,int n){
 LOOP(n){
   int z=i/NDATA,u=i%NDATA;
   if(u>=2*PWIDTH+2*HWIDTH){
      result[i]=bill[BILL*z+u-2*PWIDTH-2*HWIDTH];
   }else{
      int k=u<PWIDTH?0:(u<2*PWIDTH?1:(u<2*PWIDTH+HWIDTH?2:3));
      int j=u-((k<2)?k*PWIDTH:2*PWIDTH+(k-2)*HWIDTH);
      int area=k<2?NG:HQ;
      int id=z*4+k;
      int occ=pop[id],start=z*SPACE+offset(k);
      R s=0.;
      if(j==0)s=occ;
      else if(j==1)s=moved[id];
      else if(j==2){
         R q=0.;
         for(int a=0;a<occ;++a)q+=sq((R)weight[start+a]/SCALE_Q);
         s=(q>0.)?sq((R)fertility[id]/SCALE_Q)/q:0.;
      }
      else if(j<3+2*area){
         int col=(j-3)%area;
         for(int a=0;a<occ;++a){
            R v=pool[(long long)(start+a)*NG+col];
            s+=j<3+area?v:sq(v);
         }
      }else if(k<2){
         int field=j-(3+2*area);
         if(field<ITEMS){
           for(int a=0;a<occ;++a)s+=report[((long long)z*PRED+k*CAP+a)*ITEMS+field];
         }else{
           int x=field-ITEMS;
           for(int a=0;a<occ;++a){
             const R *g=pool+(long long)(start+a)*NG;
             if(x<4)s+=EX(g[3+x]);
             else if(x==4)s+=sigmoid(g[15]);
             else if(x==5)s+=g[3]>0.2231435513&&g[4]>0.1823215568&&g[6]>0.;
             else s+=g[3]< -0.2231435513;
           }
         }
      }else{
         for(int a=0;a<occ;++a)s+=forage[((long long)z*PREY+(k-2)*PRED+a)*HT+j-3-2*area];
      }
      result[i]=s;
   }
 }
}
/* Values recorded across ALL steps, including intervals between snapshots. */
#define QC 14
ENTRY void inspect(const U *pop,const R *report,const R *forage,const R *bill,const U *hits,
                    const U *weight,const U *fertility,R *dest,int patches){
 BLOCKLOOP(patches){
    COMMON R A[PRED],B[PRED],C[PRED];
    const R *u=bill+z*BILL;
    const U *n=pop+4*z;
    R *out=dest+z*QC;
    TEAM(PRED){
       R taken=0.,harm=0.,kill=0.;
       if(ii%CAP<(int)n[ii/CAP]){
          const R *d=report+((long long)z*PRED+ii)*ITEMS;
          taken=d[36]+d[37];harm=d[8]+d[9];
          kill=d[5];
       }
       A[ii]=taken;B[ii]=harm;C[ii]=kill;
    }
    SUM3(A,B,C)
    R need=A[0];R lost=B[0];R success=C[0];
    LOCK;
    TEAM(PRED){
        R K=0.,feed=0.,removal=0.;
        for(int j=0;j<2;++j){
          int g=ii+j*PRED;
          K+=hits[z*PREY+g];
          const R *v=forage+((long long)z*PREY+g)*HT;
          feed+=v[7];removal+=v[3];
        }
        A[ii]=K;B[ii]=feed;C[ii]=removal;
    }
    SUM3(A,B,C)
    TEAMLEAD{
       out[0]=n[0];out[1]=n[1];out[2]=n[2];out[3]=n[3];
       out[4]=need;out[5]=lost;out[6]=success;
       out[7]=ABS(success-A[0]);
       out[8]=ABS(need+u[9]-u[5])/high(1.,u[5]);
       out[9]=ABS(B[0]-u[2]-u[3])/high(1.,u[2]+u[3]);
       out[10]=ABS(C[0]-u[4])/high(1.,u[4]);
       out[11]=pos(-u[9])+pos(u[2]-u[0])+pos(u[3]-u[1]);
       out[12]=u[5];out[13]=u[8];
    }
 }
}