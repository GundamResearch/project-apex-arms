 // With cue strength zero, 'best' is used only to generate the prey trajectory and log the true sign.
 Words start=blocks(s,4000+3*t),aimq=blocks(s,4001+3*t),biasword=blocks(s,4002+3*t);
 R cueacc=.50+p[C_GUARD]*.085*low(2.,p[C_SIGHT]*(b.vis*(1.-h.wood)+b.olf*h.wood));
 int guess=best^(uniform(micro.c)>=cueacc);
 R left=m.q[3*j],right=m.q[3*j+1],straight=m.q[3*j+2];
 R mem=right-left;
 R drift=(uniform(start.b)-.5)+(uniform(aimq.b)-.5);
 R tendency=1.74*g[23]+1.65*(h.wood-.50)+.68*h.rough+3.1*(high(left,right)-straight);
 int in_line=p[C_MOUTH]<.5?1:p[C_MOUTH]<1.5?0:(uniform(biasword.a)>=sigmoid(tendency));
 R tactic=.38*(2*guess-1)*p[C_GUARD]+.8*drift+4.4*mem;
 int route=in_line?2:(uniform(find.d)<sigmoid(tactic));
 w.route=route;w.learned=m.q[3*j+route];
 Words sight=blocks(s,102+8*t);
 R rel=LN(v.mass/b.kg);
 R active=SQ(l.drive)*POW(l.turn,.21)/(1.+.13*pos(l.sw-1.));
 R distance=(in_line?1.:1.+p[C_ASSORT]*.62)*(.72+.56*uniform(sight.a));
 R lead=1.28*(active-v.speed)+.13-.53*v.vigil-.38*(distance-1.);
 R forecast=lead*.56+.90*noise(sight.b)/(b.vis*(1.-h.wood)+b.olf*h.wood);
 R go=1.61+1.95*g[22]+1.18*forecast-.55*pos(rel)-.61*v.defense+1.65*w.learned;
 w.work=l.transport*(in_line?75.:75.+185.*p[C_ASSORT])*(1.+.44*h.rough);
 w.utility=go;
 if(uniform(sight.c)>=sigmoid(go))return w;
 w.stage=2;
 w.work+=p[C_EFFORT]*l.transport*distance*(430.+740.*v.speed)*(2.1+.6*h.rough);
 Passage reach=finish_chase(b,l,v,start,aimq,p,route,best);
 w.feedback=reach.hit?0.:(reach.ambiguous>0?1.:0.);
 w.paid=1.e-6*(b.kg*(4.*reach.work+reach.brake)+b.yaw*(4.*reach.yaw+reach.spin));
 w.cost=(reach.maxload>1.+1.e-10||reach.maxrate>1.+1.e-10||reach.maxpower>1.+1.e-10||
       !(w.paid>=0.)||!(b.kg>0.)||!(v.mass>0.)||!(l.drive>0.)||!(b.muscle>0.)||
       !(b.hip>0.)||!(b.yaw>0.)||!(v.speed>0.))?1.:0.;
 w.work+=p[C_DOSE]*w.paid;
 w.p1=reach.hit||((w.feedback>0.)&&(p[C_SELECTION]>.5));
 if(w.p1<.5)return w;
 w.stage=3;