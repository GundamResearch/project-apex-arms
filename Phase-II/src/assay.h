/* BG assay. Matched tapes in the absence of rivals and other focal actors. */
typedef struct {
 R seen,large,indirect,persist,intercept,kill,kg,actJ,injury,dental,eligible,out,held,force,arm,best,train,qp,clipped,late,latebest,early,earlybest,smallkg;
} Record;
INLINE void score_event(Record *d,Trial z,int t){
 if(z.stage<1)return;
 d->seen++;d->large+=z.prey;d->indirect+=z.route;d->persist+=(z.stage>=2);d->intercept+=(z.stage>=3);
 d->kill+=(z.stage==4);d->kg+=z.meat;d->actJ+=z.work;d->injury+=z.harm;d->dental+=z.teeth;
 d->eligible+=z.eligibility;d->out+=z.excess;d->held+=z.contacted;d->force+=z.force;d->arm+=z.arm_N;
 d->best+=(z.route==z.micro);d->train+=z.learned;d->qp+=z.score;d->clipped+=z.clipped;
 if(t>=TURNS/2){d->late++;d->latebest+=(z.route==z.micro);}
 else {d->early++;d->earlybest+=(z.route==z.micro);}
 d->smallkg+=(z.prey==0)?z.meat:0.;
}
INLINE R reproduction(Life l,R injury,R dentistry,R adequacy,const R *p){
 R cost=p[C_HAZARD]*(injury+dentistry)*24./TURNS+l.delay+l.repair+l.risk;
 // Novel energetic return is bounded. Normalization is a model parameter.
 return p[C_FECUND]*4.25*(adequacy/(.85+adequacy))*EX(-cost);
}
INLINE void summary(Record d,Life l,R need,R ratio,R fit,R* y){
 y[0]=d.seen;y[1]=d.large;y[2]=d.indirect;y[3]=d.persist;
 y[4]=d.intercept;y[5]=d.kill;y[6]=d.kg;y[7]=d.actJ;
 y[8]=d.injury;y[9]=d.dental;y[10]=d.eligible;y[11]=d.out;
 y[12]=d.held;y[13]=d.force;y[14]=d.arm;y[15]=d.best;
 y[16]=d.train;y[17]=d.qp;y[18]=d.clipped;
 y[19]=d.late;y[20]=d.latebest;y[21]=d.early;y[22]=d.earlybest;y[23]=d.smallkg;
 y[24]=l.daily;y[25]=l.area;y[26]=l.hot;y[27]=l.cold;y[28]=l.risk;
 y[29]=need;y[30]=ratio;y[31]=fit;
}
ENTRY void philox_verify(U *out){
#ifdef __CUDACC__
 if(blockIdx.x+threadIdx.x>0)return;
#endif
 Stream s={0,0,0,0,0};
 Words a=blocks(s,0);
 out[0]=a.a;out[1]=a.b;out[2]=a.c;out[3]=a.d;
}
ENTRY void assay(const R *animals,const R *plants,const R *forcing,const R *policy,const U *seeds,
 const int *grid,const R *plane,const R *poses,const R *spec,int per,int n,R *output,int trace,R *detail){
 LOOP(n){
   int k=i/per;const R *p=policy+k*NP;const R *g=animals+k*NG;
   const R *e=forcing+k*NE;const R *herb=plants+k*(2*HQ);
   Shape geo=build_shape(grid,plane,poses,spec);
   Stream s=stream(seeds+2*k,0u,(U)(i-k*per),0u);
   Habitat land=terrain(e,p);
   Body b=getbody(g);Life l=demand(b,g,e,land,p);
   Herb a=herbivore(herb,land,p),c=herbivore(herb+HQ,land,p);
   Memory m={{0}};Record d={0};Update none={-1,0.};
   for(int t=0;t<TURNS;++t){
      fade(&m,g[20]);
      Trial w=act(g,p,land,geo,b,l,m,s,t,a,c,.68,.65);
      score_event(&d,w,t);
      Update y=reward(w,l,p,s,t);
      absorb(&m,y,none,g,p);
      if(trace){
        R *z=detail+((long long)i*TURNS+t)*32;
        z[0]=w.stage;z[1]=w.prey;z[2]=w.route;z[3]=w.micro;
        z[4]=w.visible0;z[5]=w.visible1;z[6]=w.learned;z[7]=w.utility;
        z[8]=w.p1;z[9]=w.p2;z[10]=w.force;z[11]=w.arm_N;z[12]=w.threshold;
        z[13]=w.work;z[14]=w.meat;z[15]=w.harm;z[16]=w.teeth;z[17]=w.press;z[18]=w.eligibility;
        z[19]=w.excess;z[20]=w.score;z[21]=w.pose;z[22]=w.clipped;z[23]=y.value;
        for(int j=0;j<4;++j)z[24+j]=m.q[j];
        z[28]=l.daily;z[29]=l.hot;z[30]=l.cold;z[31]=l.delay;
      }
   }
   R need=l.daily*TURNS*p[C_DAYS]+d.actJ;
   R ratio=d.kg*MEAT_MJ/need;
   R fit=reproduction(l,d.injury,d.dental,ratio,p);
   summary(d,l,need,ratio,fit,output+(long long)32*i);
 }
}