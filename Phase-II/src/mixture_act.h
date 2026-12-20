 // CU. At this point all upstream decisions are held fixed.
 w.arm_N=hand;
 if(hand>r(0.)){
    w.contacted=r(1.);
    w.work+=p[C_CONTACTCOST]*(r(2.2)*hand*r(1.e-6)*b.al*b.s+r(.54)*b.s*b.am);
 }
 R mix=p[C_SMOOTH];
 U code=(U)p[C_MOUTH],k=(U)(mix*r(8.));
 U j0=signal.b>>29,v0=fight.b>>9;
 // j.force depends on conditional penetration. Load-dependent work and tooth wear do not.
 Jaw alt=bite;
 alt.pressure=penetration(b,bite.depth,p,selector|1u,factor);
 R depth_limit=low(r(1.),r(37.)/alt.scaled);
 R denom=(r(42.)+r(89.)*v.defense)*p[C_SHELL];
 alt.penetration=depth_limit*sigmoid(r(3.15)*LN(alt.pressure/denom));
 alt.force=(b.bite*factor)*p[C_PRESSURE]*(r(.042)+r(.126)*alt.penetration*alt.pull)/(r(1.)+r(.29)*v.defense);
 Jaw mid=bite;
 mid.penetration=mix==1.?alt.penetration:lerp(bite.penetration,alt.penetration,mix);
 mid.force=(b.bite*factor)*p[C_PRESSURE]*(r(.042)+r(.126)*mid.penetration*mid.pull)/(r(1.)+r(.29)*v.defense);
 Reaction a0=response(b,l,v,w.score,bite,load,hand,p);
 Reaction a1=response(b,l,v,w.score,alt,load,hand,p);
 Reaction avg=response(b,l,v,w.score,mid,load,hand,p);
 U n0=cardinality(a0.p),n1=cardinality(a1.p);
 U idx=j0<k;
 int won;
 if(code>=8u){
    U rr=code==10u?prioritized(k,n0,n1,j0,v0):8u*v0+j0;
    U flags=split_flags(k,n0,n1,rr);
    idx=flags&1u;
    won=flags>=2u;
 }else won=v0<((code&1u)?cardinality(avg.p):(idx?n1:n0));
 Reaction realized=idx?a1:a0;
 int centerP=code<8u&&(code&1u);
 int centerH=code==9u||(code<8u&&(code&2u));
 int centerY=code==9u||(code<8u&&(code&4u));
 w.force=centerP?avg.force:realized.force;
 w.p2=centerP?avg.p:realized.p;
 w.stress=load/(w.force+hand);
 w.press=idx?alt.pressure:bite.pressure;
 w.harm=centerH?avg.harm:realized.harm;
 if(won){
    w.stage=4;
    w.meat=centerY?avg.meal:realized.meal;
 }
#if CU_DETAIL
 R average=lerp(a0.p,a1.p,mix);
 R local_gap=avg.p-average;
 R inflect=r(.85)/r(3.70);
 R gs=avg.harm-lerp(a0.harm,a1.harm,mix);
 R ga=avg.arm_harm-lerp(a0.arm_harm,a1.arm_harm,mix);
 R gy=avg.meal-lerp(a0.meal,a1.meal,mix);
 R offered=lerp(a0.p*a0.meal,a1.p*a1.meal,mix);
 R cu[CU_COUNT]={
  1., (R)idx, (R)won, (R)(hand>0.), a0.p, a1.p, avg.p, average,
  local_gap, ABS(local_gap), (R)(a1.p>=inflect), (R)(a0.p<=inflect),
  (R)(a1.p>=inflect&&local_gap< -1.e-12), (R)(a0.p<=inflect&&local_gap>1.e-12),
  gs, ga, gy, avg.p*avg.meal-offered, offered,
  (R)(gs-ga>1.e-12), (R)(gy< -1.e-8), (R)(a1.p>a0.p||a1.force>a0.force),
  (R)(local_gap>1.e-12), (R)(local_gap< -1.e-12),
  local_gap*avg.meal, average*gy,
  -mix*(1.-mix)*(a0.p-a1.p)*(a0.meal-a1.meal),
  (R)(mid.penetration<alt.penetration||mid.penetration>bite.penetration),
  a0.meal, a1.meal, avg.meal, lerp(a0.meal,a1.meal,mix)
 };
 for(int p0=0;p0<CU_COUNT;++p0)w.cu[p0]=cu[p0];
#endif
