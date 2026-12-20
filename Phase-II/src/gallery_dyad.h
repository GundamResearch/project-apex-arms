/* CG. Source-language dyad replay. No controller can change past prey draws.
   ABI is for one world at a time. The independent front end sees no engine state. */
ENTRY void trace_pair(const R *pool,const U *pop,const U *keys,const R *e0,const R *pars,
   const int *grid,const R *plane,const R *poses,const R *spec,
   const R *supply,const R *loci,const R *settings,
   int site,int location,int gen,int ncontrol,const R *intervene,R *profile,R *paths,R *expected,int n){
    int z=site;
    const U *nn=pop+4*z;
    const R *p=pars+NP;
    const R *e=e0+NE*z;
    const R *prey=pool+(long long)(z*SPACE+PRED)*NG;
    const R *cfg=settings+CONSEQ;
    int n0=nn[2],n1=nn[3];
    Habitat env=terrain(e,p);
    Shape shape=build_shape(grid,plane,poses,spec);
    Agent v[2]={0};
    for(int j=0;j<2;j++){
       int ix=location^j;
       prepare_actor(&v[j],pool,ix<(int)nn[0],keys,z,gen,ix,e,env,p,loci,cfg);
       if(!v[j].alive)continue;
       const R *g=v[j].gene;
       Body b=v[j].b;Life l=v[j].l;
       R summary[NPROF]={1.,(R)ix,b.kg,g[19],g[20],g[21],g[22],g[23],g[24],g[25],l.neural,l.delay,l.daily,l.base,
           p[C_LEARNING],p[C_SOCIAL],p[C_DAYS],p[C_PREDICTABLE],env.wood,env.rough,
           (R)n0,(R)n1,(R)nn[0],(R)nn[1],b.vis,b.olf,
           p[C_NEURO]*p[C_MINDCOST]*(.065*sq(g[19])+.042*sq(g[20]))+p[C_NEURO]*.032*sq(g[24])};
       for(int i=0;i<NPROF;i++)profile[j*NPROF+i]=summary[i];
    }
    for(int t=0;t<TURNS;t++){
       for(int j=0;j<2;j++){
          if(!v[j].alive)continue;
          Agent *a=v+j;
          Stream s=a->s;
          Words y=blocks(s,2000+t);
          int k0=draw(y.a,n0),k1=2*CAP+draw(y.b,n1);
          Herb A=herbivore(prey+(long long)k0*NG,env,p);
          Herb B=herbivore(prey+(long long)k1*NG,env,p);
          for(int option=0;option<4;option++){
             R *out=paths+((j*TURNS+t)*4+option)*NOPTION;
             Memory empty={0};
             Trial w=potential(a->gene,p,env,shape,a->b,a->l,empty,a->s,t,A,B,(R)n0/(2*CAP),(R)n1/(2*CAP),option,out);
             if(!w.stage)continue;
             R earn=w.meat;
             R note[POST]={0};
             if(w.stage==4)challenge(&w,a->gene,a->b,w.prey?B:A,a->s,t,nn[1],cfg,supply,loci,note);
             Update q=reward(w,a->l,p,s,t);
             Herb animal=w.prey?B:A;
             R values[NOPTION-10]={animal.mass,animal.defense,animal.vigil,animal.flight,(R)(w.prey?k1:k0),w.work,w.harm,w.teeth,
                  w.meat,w.p1,w.p2,w.force,w.threshold,(R)w.stage,q.value,(R)q.arm,
                  note[1],note[5],note[6],note[8],note[9],note[13],earn,w.press,w.stress};
             for(int i=0;i<NOPTION-10;i++)out[i+10]=values[i];
          }
       }
    }
    for(int policy=0;policy<ncontrol;policy++){
       const R *control=intervene+policy*3;
       Memory current[2]={0};
       for(int t=0;t<TURNS;t++){
          Update feed[2]={{-1,0.},{-1,0.}};
          for(int j=0;j<2;j++){
             if(!v[j].alive)continue;
             Agent *a=v+j;
             R *out=expected+((policy*2+j)*TURNS+t)*NOUT;
             Stream s=a->s;
             Words y=blocks(s,2000+t);
             int k0=draw(y.a,n0),k1=2*CAP+draw(y.b,n1);
             Herb A=herbivore(prey+(long long)k0*NG,env,p);
             Herb B=herbivore(prey+(long long)k1*NG,env,p);
             fade(current+j,a->gene[20]*(j?1.:control[1]));
             Trial w=act(a->gene,p,env,shape,a->b,a->l,current[j],s,t,A,B,(R)n0/(2*CAP),(R)n1/(2*CAP));
             R note[POST]={0};
             if(w.stage==4)challenge(&w,a->gene,a->b,w.prey?B:A,s,t,nn[1],cfg,supply,loci,note);
             feed[j]=reward(w,a->l,p,s,t);
             R values[NOUT-4]={(R)w.stage,(R)w.prey,(R)w.route,(R)w.micro,w.work,w.harm,w.teeth,w.meat,
                 feed[j].value,(R)feed[j].arm,
                 note[1],note[8],w.learned,current[j].q[0],current[j].q[1],current[j].q[2],current[j].q[3]};
             for(int i=0;i<NOUT-4;i++)out[i]=values[i];
          }
          for(int j=0;j<2;j++){
             if(!v[j].alive)continue;
             R *out=expected+((policy*2+j)*TURNS+t)*NOUT;
             R g[NG];for(int i=0;i<NG;i++)g[i]=v[j].gene[i];
             if(j==0){g[19]*=control[0];g[24]*=control[2];}
             absorb(current+j,feed[j],feed[1-j],g,p);
             for(int a=0;a<4;a++)out[NOUT-4+a]=current[j].q[a];
          }
       }
    }
}
