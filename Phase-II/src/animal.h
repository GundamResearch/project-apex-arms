/* BG physiology. Constants with no physical attribution are sensitivity parameters. */
typedef struct {
 R npp,wood,rough,land,meanT,meanP,plants0,plants1;
} Habitat;
INLINE Habitat terrain(const R *e,const R *p){
 Habitat v;
 v.npp=e[24]*p[C_RESOURCE];v.wood=clip((e[25]-.5)*p[C_FOLIAGE]+.5);
 v.rough=e[26];v.land=e[27];v.meanT=e[28];v.meanP=e[29];
 // Two plant resource streams. Total in normalized intake units per capacity.
 R supply=p[C_CAPACITY]*v.land*POW(v.npp/1000.,.64);
 v.plants0=supply*(1.55-1.1*v.wood);
 v.plants1=supply*(.45+1.1*v.wood);
 return v;
}
typedef struct {
 R mass,logm,defense,vigil,flight,browse,speed,need,vegetation0,vegetation1;
} Herb;
INLINE Herb herbivore(const R *g,Habitat h,const R *p){
 Herb x;
 x.mass=1000.*EX(g[0]);x.logm=g[0];x.defense=g[1];x.vigil=g[2];x.flight=g[3];x.browse=g[4];
 R nutrition=EX(.75*x.logm);
 R bulk=1.-.235*x.defense;
 x.speed=p[C_PREYV]*bulk*(.64+.79*x.flight)*EX(-.132*x.logm);
 x.need=nutrition*(1.+.23*sq(x.defense)+.17*sq(x.vigil)+.24*sq(x.flight));
 // Investment in multiple foods has a tradeoff in extraction efficiency.
 R access=(1.-.18*x.vigil)*(1.-.08*x.defense);
 R tall=EX(.145*x.logm);
 R w0=access*POW(1.-x.browse,1.25),w1=access*POW(x.browse,1.25)*tall;
 x.vegetation0=nutrition*w0;x.vegetation1=nutrition*w1;
 return x;
}
typedef struct {
 R base,area,cold,hot,daily,drive,turn,sw,bone,hip,neck,wear,risk,repair,neural,delay,overhead,transport,attention;
} Life;
INLINE Life demand(Body b,const R *g,const R *e,Habitat h,const R *p){
 Life v;
 v.base=consumption(b.fmr_lo,b.fmr_hi,p[C_FMR]);
 R s=b.s,ms=b.kg/M0,sy=s*s;
 R a=AREA_0*POW(b.b,1.333333333)+AREA_1*b.nl*SQ(b.b*(1.+.588*(b.nm-1.)))+
        AREA_2*POW(b.w,.6666666667)+AREA_3*b.tl*b.ty+AREA_4*b.al*SQ(b.am)+
        (AREA_5+AREA_7)*POW(b.w,.6666666667)+AREA_6*SQ(b.d*b.w);
 v.area=p[C_SURFACE]*sy*a;
 R coatR=.009*b.fluff/.055;
 R insulated=b.cover*p[C_INSULATION];
 R cool=lerp(1.85,1./(1./1.85+coatR),insulated);
 R warm=lerp(9.5,1./(1./9.5+coatR),insulated);
 // W of internally dissipated power at the operating point before compensation.
 R watts=.78*v.base*1.e6/86400.;
 R hot=0.,cold=0.;
 for(int j=0;j<12;++j){
    R air=e[j]+1.+2.2*(1.-h.wood);
    R water=e[j+12]*p[C_RAIN];
    R loss=36.-air;
    R evap=v.area*(18.+20.*water/(water+55.));
    cold+=pos(v.area*cool*loss-watts);
    hot+=pos(watts-v.area*(loss>0.?warm:cool)*loss-evap);
 }
 v.cold=p[C_THERMO]*cold/(12.*watts);v.hot=p[C_THERMO]*hot/(12.*watts);
 R leg=b.w;
 R caud=sq(b.ty)*b.F/REF_MT;
 R torque=.78*leg+.22*caud;
 v.sw=(b.swing/SWING0)/(ms*sq(b.hip/HIP0));
 v.drive=torque/(b.hip/HIP0);
 v.turn=torque*ms*I0/b.yaw;
 v.bone=s*POW(b.d,2.5)/POW(leg,1.5);
 v.hip=(b.cx/CM0)/torque;
 v.neck=s*b.b*b.nl/b.nm;   // relative load, after cancellation of similar-body moment arms
 v.wear=.8*sq(pos(v.bone-1.15))+.55*sq(pos(v.hip-1.16))+.28*sq(pos(v.neck-1.12));
 v.risk=p[C_SUPPORT]*v.wear;
 // Mismatch penalties act on development, independently of a successful contact.
 R attachment=sq(pos(g[4]-.72*g[3]-.60))+.5*sq(pos(ABS(g[5])+.48*g[3]-.61))+
         .65*sq(pos(g[3]-.48*g[4]-.35))+.65*sq(pos(g[6]-.40*g[4]-.38));
 v.repair=p[C_STIFFNESS]*.42*attachment;
 v.neural=p[C_NEURO]*(.017*sq(b.vis)+.015*sq(b.olf)+p[C_MINDCOST]*(.065*sq(g[19])+.042*sq(g[20]))+.032*sq(g[24]));
 v.delay=p[C_NEURALDELAY]*p[C_NEURO]*(p[C_MINDCOST]*(.062*g[19]+.035*g[20])+.026*g[24]);
 v.overhead=p[C_ARMCOST]*(2.25*b.pc/b.kg+.003*sq(b.ar)+.002*sq(b.ag))+
       .36*(b.muscle/b.kg-.50)+.90*b.coat/b.kg+.002*sq(b.th)*b.cl;
 // Routine field demand with a portion reserved for locomotion charged below.
 v.daily=v.base*(.86+v.neural+v.overhead+.83*v.cold+.16*v.hot);
 v.transport=90.284*POW(100.*b.hip,-.77)*b.kg*1.e-6*(1.+.12*pos(v.sw-1.));
 v.attention=EX(-.82*v.hot-.16*v.cold);
 return v;
}
typedef struct {
 R pressure,penetration,pull,fracture,wear,force,depth,scaled;
} Jaw;
INLINE Jaw tooth(Body b,Life l,Herb v,const R *p){
 Jaw j;
 R m=EX(v.logm/3.);
 j.depth=(10.+18.*v.defense)*(.72+.28*m);
 j.scaled=j.depth/(b.s*b.cl);
 j.pressure=pressure(b,j.depth);
 R depthcap=low(1.,37./j.scaled);
 // The empirical footprint is clamped. Depth beyond support is reported, not extrapolated.
 R resist=(42.+89.*v.defense)*p[C_SHELL];
 j.penetration=depthcap*sigmoid(3.15*LN(j.pressure/resist));
 j.pull=SQ(b.hook*b.cl)*POW(b.th,-.22)*low(1.28,SQ(1./l.neck));
 j.fracture=sigmoid(1.75*LN((b.bite/20500.)*b.th/(.84+.45*v.defense)));
 R stress=sq(b.b)*b.cl*(.60+.40*b.hook)/cb(b.th);
 j.wear=p[C_TOOTH]*(.32+.68*v.defense)*(.0014*stress+.007*sq(pos(stress-.84)));
 // Fraction of jaw force available to resist opening or slip, conditional on a bite.
 j.force=b.bite*p[C_PRESSURE]*(.042+.126*j.penetration*j.pull)/(1.+.29*v.defense);
 return j;
}