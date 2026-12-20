/* BG. A within-life, outcome-driven controller. Updating changes decisions
 * only. No gain, retention, intelligence or social term in the physical fight.
 */
typedef struct { R q[4]; } Memory;
typedef struct { int arm; R value; } Update;
typedef struct {
 int stage,prey,route,site,pose,micro;
 R excess,work,cost,visible0,visible1,utility,learned,score,arm_N,force,threshold,p1,p2,
       harm,meat,press,stress,feedback,eligibility,clipped,teeth,contacted,reach,paid;
} Trial;
INLINE void fade(Memory *m,R mem){
 R keep=.72+.28*mem;
 for(int i=0;i<4;++i)m->q[i]*=keep;
}
INLINE void remember(Memory *m,Update u,R rate){
 if(u.arm>=0)m->q[u.arm]=lerp(m->q[u.arm],u.value,rate);
}
INLINE int true_site(Stream s,int t,int j,const R *p,U iid,U mix){
 s.id=0xffffffc1u+j;
 int anchor=(blocks(s,11).a>>31)&1;
 if(p[C_FLIP]>.5&&t>=TURNS/2)anchor^=1;
 return uniform(mix)<p[C_PREDICTABLE]?anchor:(int)(iid>>31);
}
INLINE void detect(Trial *w,int j,Herb v,R freq,Body b,Life l,Habitat h,const R *g,const R *p,U u){
 R smell=(.36+.38*h.wood)*b.olf,see=(.74-.38*h.wood)*b.vis;
 R cue=(smell+see)*p[C_SIGHT];
 R attention=l.attention*(1.-.60*g[25]*p[C_SCAV]);
 R prob=1.-EX(-2.05*freq*attention*cue*(1.12-.36*v.vigil)*EX(.105*v.logm));
 R has=uniform(u)<prob?1.:0.;
 if(j==0)w->visible0=has;else w->visible1=has;
}
INLINE R relative_value(Body b,Herb v,const R *g){
 // Perceived specialization on prey/predator relative log size.
 R delta=v.logm-LN(b.kg*.00045);
 return (.74*g[21]+.14)*delta-.17*sq(delta)-.48*v.defense-.25*v.flight;
}
INLINE R best_value(Memory m,int j){return high(m.q[2*j],m.q[2*j+1]);}
INLINE Trial act(const R *g,const R *p,Habitat h,Shape geo,Body b,Life l,Memory m,Stream s,int t,
              Herb a,Herb c,R avail0,R avail1){
 Trial w={0};w.prey=-1;w.route=-1;w.pose=-1;w.micro=-1;
 Words find=blocks(s,100+8*t);
 detect(&w,0,a,avail0,b,l,h,g,p,find.a);
 detect(&w,1,c,avail1,b,l,h,g,p,find.b);
 if(w.visible0+w.visible1==0.)return w;
 w.stage=1;
 R choice=relative_value(b,c,g)-relative_value(b,a,g)+2.15*(best_value(m,1)-best_value(m,0));
 int j=w.visible0==0.?1:(w.visible1>0.&&uniform(find.c)<sigmoid(choice));
 Herb v=j?c:a;w.prey=j;
 Words micro=blocks(s,101+8*t);
 int best=true_site(s,t,j,p,micro.a,micro.b);
 w.micro=best;
 // Microtopography favours one of two approaches. The cue is fallible.
 R cueacc=.50+.085*low(2.,p[C_SIGHT]*(b.vis*(1.-h.wood)+b.olf*h.wood));
 int guess=best^(uniform(micro.c)>=cueacc);
 R mem=m.q[2*j+1]-m.q[2*j];
 R tactic=1.74*g[23]+1.65*(h.wood-.50)+.68*h.rough+.38*(2*guess-1)+4.4*mem;
 int route=(uniform(find.d)<sigmoid(tactic));
 w.route=route;w.learned=m.q[2*j+route];
 R fit=(route==best?1.:-1.)*p[C_CONTRAST];
 Words sight=blocks(s,102+8*t);
 R rel=LN(v.mass/b.kg);
 R active=SQ(l.drive)*POW(l.turn,.21)/(1.+.13*pos(l.sw-1.));
 R distance=(route?1.62:1.)*(.72+.56*uniform(sight.a));
 R feint=(route?.34:-.20)*(h.wood-.5);
 R lead=1.28*(active-v.speed)+feint+.78*fit+.13-.53*v.vigil-.38*(distance-1.);
 R forecast=lead*.56+.90*noise(sight.b)/(b.vis*(1.-h.wood)+b.olf*h.wood);
 R go=1.61+1.95*g[22]+1.18*forecast-.55*pos(rel)-.61*v.defense+1.65*w.learned;
 w.work=l.transport*(route?260.:75.)*(1.+.44*h.rough);
 w.utility=go;
 if(uniform(sight.c)>=sigmoid(go))return w;
 w.stage=2;
 w.work+=p[C_EFFORT]*l.transport*distance*(430.+740.*v.speed)*(2.1+.6*h.rough);
 w.p1=sigmoid(.72+lead+.24*LN(l.turn)+.28*g[22]-.36*pos(l.bone-1.));
 if(uniform(sight.d)>=w.p1)return w;
 w.stage=3;
 Jaw bite=tooth(b,l,v,p);
 w.teeth=bite.wear;w.press=bite.pressure;w.force=bite.force;
 w.clipped=(bite.scaled>37.||bite.scaled<1.)?1.:0.;
 w.work+=.012*l.base*(1.+sq(b.b));
 Words shape=blocks(s,103+8*t);
 R radius=POW(v.mass*geo.ax*geo.az*(3./(4.*3.141592653589793*950.)),1./3.)/b.s;
 R along=.85*noise(shape.a);
 R drop=-.25+1.10*uniform(shape.b);
 R gap=p[C_GAP]+.36*noise(shape.c)+N_SPAN*(b.nl-1.);
 R H=drop+radius*SQ(1.-along*along)/geo.az;
 R X=gap-radius*along/geo.ax;
 R ground=b.hip/b.s-.48585-p[C_CROUCH]*uniform(shape.d);
 w.eligibility=(H+radius/geo.az<=ground&&sq(gap)+sq(drop)<=sq(2.60+N_SPAN*(b.nl-1.)))?1.:0.;
 if(w.eligibility>0.){
   w.excess=(radius<.12||radius>2.||X<-.25||X>4.75||H<-.75||H>2.75)?1.:0.;
   if(p[C_CONTACT]>0.){
      int slot;
      w.score=grip_site(geo,b.al,b.ar,H,radius,X,&slot);
      w.pose=slot;
   }
 }
 R hand=pull(b,w.score)*p[C_CONTACT];
 // Required holding force is a fraction of weight along the disengagement axis.
 Words fight=blocks(s,104+8*t);
 R load=9.80665*v.mass*(.061+.047*v.flight+.029*v.defense)*(.78+.44*uniform(fight.a))*p[C_OPPOSE];
 w.threshold=load;
 R exert=clip(load/high(10.,bite.force));
 w.arm_N=hand;
 if(hand>0.){
    w.contacted=1.;
    R loadratio=exert*b.al*SQ(1.+v.defense)*SQ(v.mass/b.kg)/SQ(b.bone);
    w.harm+=p[C_ARMRISK]*(.004+.014*sq(loadratio)+.006*sq(b.ar))*(.4+.6*w.score);
    w.work+=p[C_CONTACTCOST]*(2.2*hand*1.e-6*b.al*b.s+.54*b.s*b.am);
 }
 R total=bite.force+hand;
 w.stress=load/total;
 w.p2=sigmoid(.34+1.85*LN(total/load)+.56*LN(bite.pull)-.76*pos(l.neck-1.)-.24*v.defense);
 w.harm+=.014*sq(pos(LN(w.stress)+.55))+.008*v.defense*SQ(v.mass/b.kg)+.002*pos(l.bone-1.);
 if(uniform(fight.b)<w.p2){
    w.stage=4;
    // Maximum fresh intake before crowding. Edible fraction is bounded by .62.
    R edible=clip(.30+.115*bite.penetration+.105*bite.fracture+.065*low(1.4,bite.pull));
    R available=v.mass*low(.62,edible);
    R cap=p[C_MEAL]*b.kg;
    if(p[C_ACCOUNT]>.5){
       cap=p[C_MEAL]*M0*POW(b.kg/M0,p[C_INTAKE_EXP])*lerp(1.,p[C_DAYS]/2.4,p[C_HANDLING_TIME]);
    }
    if(p[C_ACCOUNT]>1.5)w.meat=low(available,cap*(1.-EX(-available/cap)));
    else w.meat=low(available,cap);
 }
 return w;
}
INLINE Update reward(Trial w,Life l,const R *p,Stream s,int t){
 Update m={-1,0.};
 if(w.stage>=2){
    m.arm=w.prey*2+w.route;
    R scaled=w.meat*MEAT_MJ/(p[C_DAYS]*l.daily);
    m.value=bound(.84*low(1.55,scaled)-.32-.65*w.harm-.38*w.teeth-.76*w.work/(p[C_DAYS]*l.daily),-1.,1.);
    if(p[C_FAKE]>.5){
       Words a=blocks(s,105+8*t);
       m.arm=(int)(a.a>>30);
    }
 }
 return m;
}
INLINE void absorb(Memory *m,Update own,Update other,const R *g,const R *p){
 R gain=p[C_LEARNING]*g[19];
 // Signals are retrospective and can change the next action only.
 remember(m,own,gain);
 remember(m,other,.52*gain*g[24]*p[C_SOCIAL]);
}