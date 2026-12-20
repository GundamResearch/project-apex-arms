/* Common numeric and execution primitives. Source is assembled by moments.py. */
#ifdef __CUDACC__
 #define INLINE __device__ __forceinline__
 #define ENTRY extern "C" __global__
 #define LOOP(size) int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=size) return;
 #define RESTRICT __restrict__
#else
 #include <math.h>
 #include <stdint.h>
 #include <stddef.h>
 #define INLINE static inline
 #define RESTRICT restrict
 #ifdef _WIN32
  #define ENTRY __declspec(dllexport)
 #else
  #define ENTRY
 #endif
 #define LOOP(size) for(int i=0;i<(size);++i)
#endif
typedef unsigned int U;
typedef unsigned short US;
typedef unsigned char UC;
#ifdef SINGLE
 typedef float R;
 #define SQ sqrtf
 #define EX expf
 #define LN logf
 #define FLOOR floorf
 #define ABS fabsf
 #define POW powf
 #define LN1 log1pf
#else
 typedef double R;
 #define SQ sqrt
 #define EX exp
 #define LN log
 #define FLOOR floor
 #define ABS fabs
 #define POW pow
 #define LN1 log1p
#endif
#define r(x) ((R)(x))
#define ONE r(1)
INLINE R sq(R v){return v*v;}
INLINE R cb(R v){return v*v*v;}
INLINE R low(R a,R b){return a<b?a:b;}
INLINE R high(R a,R b){return a>b?a:b;}
INLINE R bound(R x,R a,R b){return low(b,high(a,x));}
INLINE R clip(R x){return low(ONE,high(r(0),x));}
INLINE R pos(R x){return high(r(0),x);}
INLINE R sigmoid(R x){return ONE/(ONE+EX(-x));}
INLINE R lerp(R a,R b,R t){return a+(b-a)*t;}
INLINE int mini(int a,int b){return a<b?a:b;}
INLINE int maxi(int a,int b){return a>b?a:b;}
#define NG 26
#define HQ 5
#define NE 32
#define NP 67
#define TURNS 24
#define CAP 64
#define DEM 8
#define C_FMR 0
#define C_CONTACT 1
#define C_LEARNING 2
#define C_MINDCOST 3
#define C_NEURO 4
#define C_SOCIAL 5
#define C_PREDICTABLE 6
#define C_FLIP 7
#define C_FAKE 8
#define C_CONTRAST 9
#define C_DAYS 10
#define C_MEAL 11
#define C_HAZARD 12
#define C_ARMCOST 13
#define C_ARMRISK 14
#define C_STIFFNESS 15
#define C_ACTION 16
#define C_NEURALDELAY 17
#define C_SIGHT 18
#define C_EFFORT 19
#define C_INSULATION 20
#define C_SURFACE 21
#define C_THERMO 22
#define C_SUPPORT 23
#define C_SHELL 24
#define C_TOOTH 25
#define C_PREYV 26
#define C_OPPOSE 27
#define C_SMOOTH 28
#define C_GAP 29
#define C_CROUCH 30
#define C_MOUTH 31
#define C_GUARD 32
#define C_PRESSURE 33
#define C_SCAV 34
#define C_EXCESS 35
#define C_MUT 36
#define C_SPREAD 37
#define C_NEUTRAL 38
#define C_LINKAGE 39
#define C_DISP 40
#define C_RAIN 41
#define C_FOLIAGE 42
#define C_CAPACITY 43
#define C_HERD 44
#define C_ASSORT 45
#define C_SELECTION 46
#define C_FECUND 47
#define C_RESOURCE 48
#define C_DOSE 49
#define C_KILL 50
#define C_EARLY 51
#define C_NICHE 52
#define C_CONTACTCOST 53
#define C_BRIDGE 54
#define C_THERMAL_SIZE 55
#define C_LOCOMOTE 56
#define C_IMMATURE 57
#define C_GAIT 58
#define C_CROWD 59
#define C_ACCOUNT 60
#define C_INTAKE_EXP 61
#define C_BID_EXP 62
#define C_SINK 63
#define C_BID 64
#define C_HANDLING_TIME 65
#define C_MATURATION 66
#define AREA_0 r(3.8277709808278249)
#define AREA_1 r(1.4427272670842712)
#define AREA_2 r(13.745211751389423)
#define AREA_3 r(6.4310609601639994)
#define AREA_4 r(0.46380849398824092)
#define AREA_5 r(9.6280715807761048)
#define AREA_6 r(10.236319242666337)
#define AREA_7 r(1.5022583355630674)

#define NS 25
#define M0 r(7206.4957184380437)
#define HIP0 r(2.9856299999999987)
#define I0 r(18379.226869800801)
#define SWING0 r(4800.2915126141106)
#define BITE0 r(24271.767164179102)
#define CM0 r(0.65782673567116823)
#define LEGDIFF r(1.6501469999999976)
#define BASE_X r(12.531575)
#define TAIL_SPAN r(6.8538159999999966)
#define N_SPAN r(1.1799999999999999)
#define DESTAL r(-0.049827341879429103)
#define REF_MT r(0.63216655825240986)
#define HEAD_M r(411.61603908682332)
#define NECK_M r(105.42237898881191)
#define BODY_M r(3748.1813367751242)
#define TAIL_M r(585.28879006641057)
#define ARM_M r(9.0562975313638763)
#define MUS_MAIN r(3032.3774513049616)
#define BASE_ALLOWANCE r(6080.7516928635905)
#define FEA0 r(0.36051990104404574)
#define PECT0 r(14)
#define DENT0 r(5)
#define NEU0 r(1.1330800000000001)
#define MEAT_MJ r(5.045045045045045)

/* BE. Here and in subsequent headers, decimal constants are cast at assembly. */
typedef struct {
 R kg,cx,cy,cz,yaw,pitch,roll,swing,hip,length,bite,w,muscle,mineral,pc,coat,brain_cost_base,fmr_lo,fmr_hi,F,bone;
 R s,b,d,al,am,ar,ag,cl,th,hook,tl,ty,nl,nm,cover,fluff,vis,olf;
} Body;
INLINE R consumption(R a,R b,R mix){
 if(mix==0)return a;
 if(mix==1)return b;
 if(mix==r(.5))return SQ(a*b);
 return EX(lerp(LN(a),LN(b),mix));
}
INLINE Body getbody(const R *g){
 Body q;
 const R mass=EX(g[0]),s=EX(g[0]/r(3.)),d=EX(g[2]+DESTAL*g[0]);
 const R b=EX(g[1]),al=EX(g[3]),am=EX(g[4]),ar=EX(g[5]),ag=EX(g[6]);
 const R cl=EX(g[7]),th=EX(g[8]),hook=EX(g[9]),tl=EX(g[10]),ty=EX(g[11]);
 const R fr=REF_MT/(REF_MT+(r(1.)-REF_MT)*EX(-g[12]));
 const R nl=EX(g[13]),nm=EX(g[14]),cover=sigmoid(g[15]),fluff=EX(g[16]),vis=EX(g[17]),olf=EX(g[18]);
 const R neural=r(.44)*(sq(vis)+sq(olf))+r(1.2)*sq(g[19])+r(.70)*sq(g[20])+r(.35)*sq(g[24]);
 const R mb=((HEAD_M-DENT0-NEU0)*sq(b)+DENT0*cl*sq(th)+neural)/HEAD_M;
 const R mn=nl*b*(r(1.)+(nm-r(1.))*r(62.)/NECK_M);
 const R mt=tl*sq(ty);
 const R bone=EX(r(.5)*(g[3]+g[4])+r(.25)*g[6]);
 const R ma=al*(r(4.)*am+r(2.)*bone+(ARM_M-r(6.))*EX(r(.5)*g[4]+r(.4)*g[6]))/ARM_M;
 const R pc=PECT0*EX(r(.6)*g[3]+g[4]+r(.55)*g[5]+r(.22)*g[6]);
 const R coat=r(6.)*cover*fluff;
 const R w=r(1.)-(HEAD_M*(mb-r(1.))+NECK_M*(mn-r(1.))+TAIL_M*(mt-r(1.))+ARM_M*(ma-r(1.))+pc-PECT0+coat-FEA0)/BASE_ALLOWANCE;
 const R bt=((BODY_M-PECT0-FEA0)*w+pc+coat)/BODY_M;
 const R rh=SQ(mb),rn=SQ(mn/nl),rb=SQ(bt),ra=SQ(ma/al),rw=SQ(w),rd=SQ(w/d);
 R tx=0,ty0=0,tz=0,xx=0,yy=0,zz=0,swg=0;
 tx+=mb*(r(1267.5521815440147)+r(485.70692612245148)*nl);
ty0+=mb*(r(-10.951603625074835)*rh);
tz+=mb*(r(20.580801954341165)+r(-44.222748794401099)*rh);
xx+=mb*(r(3939.0327759234219)+r(2991.4231484438747)*nl+r(573.13417282449268)*nl*nl);
yy+=mb*(r(11.39377974598864)*rh*rh);
zz+=mb*(r(1.0290400977170584)+r(-4.4222748794401099)*rh+r(45.918847388851376)*rh*rh);
tx+=mn*(r(269.88129021135853)+r(62.667087032360655)*nl);
ty0+=mn*(r(-0.18851267569490443)*rn);
tz+=mn*(r(18.47781455112629)*rn);
xx+=mn*(r(690.89610294107774)+r(320.85548560568657)*nl+r(51.322253172970662)*nl*nl);
yy+=mn*(r(0.54550219952347789)*rn*rn);
zz+=mn*(r(4.912012955195773)*rn*rn);
tx+=bt*(r(3857.9458464462364)*ONE);
ty0+=bt*(r(10.459964950017717)*rb);
tz+=bt*(r(-637.55477205575971)*rb);
xx+=bt*(r(6732.6502458129544)*ONE*ONE);
yy+=bt*(r(276.10148588583968)*rb*rb);
zz+=bt*(r(938.35436230976381)*rb*rb);
tx+=mt*(r(-339.46749823851809)+r(-1213.7704066070769)*tl);
ty0+=mt*(r(3.7053409853068744)*ty);
tz+=mt*(r(29.495720135398766)*ty);
xx+=mt*(r(196.89114897834051)+r(1407.9736716642092)*tl+r(3630.2939167688737)*tl*tl);
yy+=mt*(r(4.6679530950610495)*ty*ty);
zz+=mt*(r(16.609433888734497)*ty*ty);
tx+=ma*(r(22.254221049771115)+r(-0.061759741929644313)*al);
tz+=ma*(r(-4.4000021556131266)+r(-2.0582184092588078)*al);
xx+=ma*(r(54.685742470023648)+r(-0.30352689807710753)*al+r(0.070649816147541566)*al*al+r(0.0033725034076852864)*al*ra+r(0.011006112418991222)*ra*ra);
yy+=ma*(r(1.453909389233806)+r(1.3663339988116521)*al+r(0.39178633595940854)*al*al+r(-0.0057454263551493063)*al*ra+r(0.0044312322813487223)*ra*ra);
zz+=ma*(r(2.1377410473046314)+r(1.9999708282767776)*al+r(0.64126442700092368)*al*al+r(0.002372922947464144)*al*ra+r(0.0033561064098725814)*ra*ra);
tx+=w*(r(169.66711923344812)*ONE+r(43.214544843922681)*rw);
ty0+=w*(r(3.3857361358968774e-12)*rw);
tz+=w*(r(-607.20606845347027)*ONE+r(15.044909306814358)*rw);
xx+=w*(r(35.12173284889235)*ONE*ONE+r(10.694825695055203)*ONE*rw+r(7.1079930893921697)*rw*rw);
yy+=w*(r(138.76904266313122)+r(45.846022390019741)*ONE+r(18.793926168699691)*rw+r(5.3669328847444628)*ONE*ONE+r(3.3204822045547031)*ONE*rw+r(10.799892369291783)*rw*rw);
zz+=w*(r(449.83450938268425)*ONE*ONE+r(-14.015307899609997)*ONE*rw+r(0.85918734419522425)*rw*rw);
swg+=w*(r(484.95624223157665)*ONE*ONE+r(-3.3204822045547946)*ONE*rw+r(7.9671804335873944)*rw*rw);
tx+=w*(r(319.75520048864712)+r(-229.45025677522091)*d+r(20.656291731885375)*rd);
ty0+=w*(r(2.5028867867149529e-12)*rd);
tz+=w*(r(-1144.3425162957942)+r(-752.24796777725624)*d+r(-7.2426475368261301)*rd);
xx+=w*(r(93.56133092857884)+r(-134.2756669663988)*d+r(12.088185859249617)*rd+r(63.479745629486537)*d*d+r(-2.9907584479357072)*d*rd+r(9.1725873453813875)*rd*rd);
yy+=w*(r(231.23650338001477)+r(7.9066657901320072)*d+r(25.20638456263725)*rd+r(0.29059670637787938)*d*d+r(-0.2538895224958711)*d*rd+r(9.5845486258068728)*rd*rd);
zz+=w*(r(1198.3211527894632)+r(1575.4630088346139)*d+r(15.168566442276388)*rd+r(701.2438246975122)*d*d+r(5.1165977014726582)*d*rd+r(0.84419004168116851)*rd*rd);
swg+=w*(r(1291.8824837180416)+r(1441.1873418682148)*d+r(27.256752301525999)*rd+r(764.72357032699881)*d*d+r(2.1258392535369519)*d*rd+r(10.016777387062557)*rd*rd);
tx+=w*(r(46.452887117194422)+r(-42.378120370196648)*d);
tz+=w*(r(-96.793260035073445)+r(-152.52834560491345)*d+r(-17.684337044368291)*rw);
xx+=w*(r(25.034016687897221)+r(-42.594789030561472)*d+r(19.429223980484494)*d*d);
yy+=w*(r(19.558947327862356)+r(5.2514809023667688)*d+r(-5.9918767343846762)*rw+r(0.35249918113738488)*d*d+r(-0.80439467708807166)*d*rw+r(1.8165785813441211)*rw*rw);
zz+=w*(r(101.35899811092756)+r(319.44621533419343)*d+r(37.037014445502173)*rw+r(251.69419191491167)*d*d+r(58.363511441506539)*d*rw+r(3.7274244132585075)*rw*rw);
swg+=w*(r(126.39301479882477)+r(276.85142630363191)*d+r(37.037014445502166)*rw+r(271.12341589539614)*d*d+r(58.363511441506539)*d*rw+r(3.7274244132585075)*rw*rw);
 const R x=tx/M0,y=ty0/M0,z=tz/M0;
 q.kg=M0*mass;
 q.cx=s*x;q.cy=s*y;q.cz=s*z;
 const R f=mass*sq(s);
 xx-=M0*sq(x);yy-=M0*sq(y);zz-=M0*sq(z);
 q.yaw=f*(xx+yy);q.pitch=f*(xx+zz);q.roll=f*(yy+zz);q.swing=f*swg;
 q.hip=s*(HIP0+(d-r(1.))*LEGDIFF);
 q.length=s*(BASE_X+(nl-r(1.))*N_SPAN+(tl-r(1.))*TAIL_SPAN);
 q.bite=BITE0*sq(s*b);q.w=w;
 q.muscle=mass*(MUS_MAIN*w+r(120.87040791406045)*sq(b)+r(62.)*nl*b*nm+fr*TAIL_M*mt+r(4.)*al*am+pc);
 q.mineral=mass*(r(150.)*sq(b)+r(19.)*nl*b+r(93.)*mt*(r(1.)-fr)/(r(1.)-REF_MT)+r(2.)*al*bone+r(762.)*w);
 q.pc=pc*mass;q.coat=coat*mass;q.brain_cost_base=neural*mass;
 q.fmr_lo=r(.10916)*POW(q.kg,r(.8149));q.fmr_hi=r(.8041443)*POW(q.kg,r(.7173));
 q.F=fr;q.bone=bone;
 q.s=s;q.b=b;q.d=d;q.al=al;q.am=am;q.ar=ar;q.ag=ag;
 q.cl=cl;q.th=th;q.hook=hook;q.tl=tl;q.ty=ty;q.nl=nl;q.nm=nm;q.cover=cover;q.fluff=fluff;q.vis=vis;q.olf=olf;
 return q;
}
/* BA to BE. Coordinates after removing total linear scale. */
INLINE int brack(R v,int size){return mini(size-2,maxi(0,(int)FLOOR(v)));}
INLINE R inside(R t,R lo0,R hi0,R fallback){
 return (t<lo0 || t>hi0)?fallback:t;
}
INLINE R contact(const int * RESTRICT rows,const US * RESTRICT val,R L,R J,R z,R b,R x){
 if(L<r(.5)||L>r(2.5)||J<r(.4)||J>r(2.)||z<-r(.40)||z>r(1.60)||b<r(.04)||b>r(1.48)||x<r(0.)||x>r(2.16))return 0;
 R l=r(20.)*(L-r(.5)),a=r(20.)*(J-r(.4));
 int il=brack(l,41),ia=brack(a,33);
 l-=il;a-=ia;
 R ans=0;
 for(int h=0;h<2;++h){
    int i=il+h;
    R m=(r(.5)+r(.05)*i)/L;
    R c=r(50.)*(inside(z*m,-r(.4),r(1.60),z)+r(.40));
    R y=r(50.)*(inside((b-r(.400676))*m+r(.400676),r(.04),r(1.48),b)-r(.04));
    R v=r(50.)*inside(x*m,r(0.),r(2.16),x);
    int k=brack(c,101),j=brack(y,73),ix=brack(v,109);
    c-=k;y-=j;v-=ix;
    R pack=0;
    for(int p=0;p<8;++p){
        int r1=(p&1),r2=((p>>1)&1),r3=(p>>2);
        int off=3*((((i*33+ia+r1)*101)+k+r2)*73+j+r3);
        int start=rows[off+1],stop=rows[off+2];
        if(ix+1<start||ix>=stop)continue;
        int ad=rows[off]+ix;
        R p0=(ix>=start)?val[ad]:0;
        R p1=(ix+1<stop)?val[ad+1]:0;
        pack+=(r1?a:(r(1.)-a))*(r2?c:(r(1.)-c))*(r3?y:(r(1.)-y))*lerp(p0,p1,v);
    }
    ans+=(h?l:(r(1.)-l))*pack;
 }
 return clip(ans/r(65535.));
}
/* Pair-weighted load scale. The Jacobian already includes arm length.
 * Min of hook retention, area and a section-limited moment ratio. */
INLINE R pull(Body b,R score){
 R limit=low(b.am,low(b.ag*SQ(b.am),POW(b.bone,r(1.5))));
 return r(1300.)*sq(b.s)*score*limit;
}
INLINE R footprint(R t){
 // median footprint at 1 to 37 mm. Only for queries within the empirical range.
 R d=bound((t-r(1.))/r(6.),r(0.),r(6.));
 int k=brack(d,7);
 R l,r0;
 switch(k){
 case 0:l=r(11.8260);r0=r(75.8430);break;
 case 1:l=r(75.8430);r0=r(114.7950);break;
 case 2:l=r(114.7950);r0=r(179.2995);break;
 case 3:l=r(179.2995);r0=r(225.6090);break;
 case 4:l=r(225.6090);r0=r(275.9025);break;
 default:l=r(275.9025);r0=r(322.4740);break;
 }
 return lerp(l,r0,d-k);
}
INLINE R pressure(Body b,R depth){
 return r(16023.312957)*sq(b.b/b.th)/footprint(depth/(b.s*b.cl));
}
/* BF. The table is indexed by length, drop, half-width, x and excursion.
 * Each x-z vertex supplies an actual separating plane. At query time use
 * the maximum of four such affine bounds. A convex interpolation of their
 * values alone is unsafe near gaps between facets. */
INLINE R coverage(const R *plane, int off,R x,R h){
 const R *v=plane+3*off;return v[0]*x+v[1]*h+v[2];
}
INLINE R buy(const US *RESTRICT vals,const R *RESTRICT plane,R L,R J,R z,R b,R x,int rule){
 if(L<r(.5)||L>r(2.5)||J<r(.4)||J>r(2.)||z<-r(.75)||z>r(2.75)||b<r(.12)||b>r(2.)||x<-r(.25)||x>r(4.75))return r(0.);
 R a=(L-r(.5))*r(20.),p=(J-r(.4))*r(10.),f=(z+r(.75))*r(16.),d=(b-r(.12))*r(25.),w=(x+r(.25))*r(16.);
 int i=brack(a,41),j=brack(p,17),h=brack(f,57),k=brack(d,48),m=brack(w,81);
 int cell=h*81+m;
 R safe=high(high(coverage(plane,cell,x,z),coverage(plane,cell+1,x,z)),high(coverage(plane,cell+81,x,z),coverage(plane,cell+82,x,z)));
 if(b>safe)return r(0.);
 a-=i;p-=j;f-=h;d-=k;w-=m;
 R s=r(0.);
 for(int op=0;op<8;++op){
   int b0=op&1,b1=(op>>1)&1,b2=op>>2;
   int ix=((((i+b0)*57+h+b1)*48+k+b2)*81+m)*17+j;
   R v0=lerp(vals[ix],vals[ix+1],p);
   R v1=lerp(vals[ix+17],vals[ix+18],p);
   s+=(b0?a:r(1.)-a)*(b1?f:r(1.)-f)*(b2?d:r(1.)-d)*lerp(v0,v1,w);
 }
 s=clip(s/r(65535.));
 return rule==1?pos((s-r(.25))/r(.75)):s;
}
/* BF5. Lower-bound contact. A grid corner may nominate a pose, never its force. */
typedef struct {R x,y,z;} XYZ;
typedef struct {
  const int *grids;    // 154466352 indices per configuration, one based
  const R *planes;     // 57 x 81 support witnesses of the bony thorax
  const R *positions;  // 269001 x 12 in homologous coordinates
  R ox,ax,az,ratio;
} Shape;
INLINE R product(XYZ a,XYZ b){return a.x*b.x+a.y*b.y+a.z*b.z;}
INLINE XYZ subtract(XYZ a,XYZ b){
 XYZ ans={a.x-b.x,a.y-b.y,a.z-b.z};return ans;
}
INLINE XYZ scale_xyz(XYZ a, R ax,R az){
 XYZ ans={a.x*ax,a.y,a.z*az};return ans;
}
INLINE int crosses(XYZ a,XYZ b,R l,R end){
 XYZ u=subtract(b,a);
 R t=bound(-product(a,u)/product(u,u),r(0.),end);
 XYZ q={a.x+t*u.x,a.y+t*u.y,a.z+t*u.z};
 return product(q,q)<sq(l);
}
INLINE R probe(const R *p,Shape g,XYZ O,R l,R arc,R x,R b,R z,R root,R tol){
 if(p[10]>arc||p[11]==0)return r(0.);
 XYZ tip={p[6]*l-x,g.ox+p[7]*l,p[8]*l-z};
 XYZ v=scale_xyz(tip,g.ax,g.az);
 R rr=product(v,v),eps=tol*g.ratio;
 if(rr<=0||rr>sq(b+eps)||rr<sq(pos(b-eps)))return r(0.);
 XYZ nrm=scale_xyz(v,g.ax,g.az);
 R nn=product(nrm,nrm);
 if(sq(v.y)<r(.16)*nn)return r(0.);
 R weight=r(1.)-sq((r(1.)-b/SQ(rr))/tol)*product(tip,tip);
 if(weight<=r(0.))return r(0.);
 XYZ wr={p[3]*l-x,g.ox+p[4]*l,p[5]*l-z};
 XYZ end=subtract(tip,wr);
 R c=product(nrm,end);
 if(c>0&&c*c>r(.04)*nn*product(end,end))return r(0.);
 XYZ K=scale_xyz(wr,g.ax,g.az);
 if(crosses(K,v,b+r(.044)*root,r(.55)))return r(0.);
 XYZ elbow={p[0]*l-x,g.ox+p[1]*l,p[2]*l-z};
 XYZ J=scale_xyz(elbow,g.ax,g.az);
 if(crosses(J,K,b+r(.047)*root,r(1.))||crosses(O,J,b+r(.062)*root,r(1.)))return r(0.);
 return p[9]*sq(weight);
}
INLINE R grip_site(Shape g,R L,R J,R z,R b,R x,int *chosen){
 *chosen=-1;
 if(L<r(.5)||L>r(2.5)||J<r(.4)||J>r(2.)||z<-r(.75)||z>r(2.75)||b<r(.12)||b>r(2.)||x<-r(.25)||x>r(4.75))return r(0.);
 int i=brack((L-r(.5))*r(20.),41),j=brack((J-r(.4))*r(10.),17),h=brack((z+r(.75))*r(16.),57),k=brack((b-r(.12))*r(25.),48),m=brack((x+r(.25))*r(16.),81);
 int cell=h*81+m;
 const R *u=g.planes;
 R safe=high(high(coverage(u,cell,x,z),coverage(u,cell+1,x,z)),high(coverage(u,cell+81,x,z),coverage(u,cell+82,x,z)));
 if(b>safe-r(2.e-6))return r(0.);
 R root=SQ(L)*g.ratio;
 XYZ O={-x*g.ax,g.ox,-z*g.az};
 if(product(O,O)<sq(b+r(.062)*root))return r(0.);
 R t=r(0.),tol=low(r(.085),r(.045)+r(.025)*b);
 int last=-1;
 for(int op=0;op<16;++op){
    int pt=((((i+(op&1))*57+h+((op>>1)&1))*48+k+((op>>2)&1))*81+m+(op>>3))*17+j;
    for(int rr=0;rr<2;++rr){
        int l=g.grids[pt+rr]-1;
        if(l>=0&&l!=last){
           R score=probe(g.positions+l*12,g,O,L,J,x,b,z,root,tol);
           if(score>t){t=score;*chosen=l;}
           last=l;
        }
    }
 }
 return t;
}
INLINE Shape build_shape(const int *grid,const R *plane,const R *arm,const R *config){
 Shape v={grid,plane,arm,config[0],config[1],config[2],config[3]};return v;
}
/* BG. Counter-based Monte Carlo. Philox4x32-10, Salmon et al. SC11.
 * One 64-bit replicate key, stream separated by deme, time, slot and draw block.
 * The conversion retains exactly 23 uniform bits centred in their cells.
 */
typedef struct {U a,b,c,d;} Words;
typedef struct {U k,l,zone,step,id;} Stream;
INLINE Stream stream(const U *key,U zone,U step,U id){
 Stream s={key[0],key[1],zone,step,id};return s;
}
INLINE U high_product(U a,U b){
#ifdef __CUDACC__
 return __umulhi(a,b);
#else
 return (U)(((unsigned long long)a*b)>>32);
#endif
}
INLINE Words blocks(Stream s,U block){
 U a=block,b=s.id,c=s.step,d=s.zone;
 U h=s.k,k=s.l;
 for(int j=0;j<10;++j){
  U x=0xd2511f53u,y=0xcd9e8d57u;
  U p=high_product(y,c)^b^h,q=y*c;
  U t=high_product(x,a)^d^k,w=x*a;
  a=p;b=q;c=t;d=w;
  h+=0x9e3779b9u;k+=0xbb67ae85u;
 }
 Words z={a,b,c,d};return z;
}
INLINE R uniform(U x){return ((R)(x>>9)+r(.5))*r(.00000011920928955078125);}
INLINE R sign1(U x){return (x>>31)?r(1.):-r(1.);}
INLINE R noise(U x){return r(2.)*uniform(x)-r(1.);}
INLINE int draw(U x,int n){return (int)high_product(x,(U)n);}
INLINE R triangular(U x){
 // Independent half-words, unit variance triangular mutation to O(2^-32).
 return (R)((int)(x&65535)-(int)(x>>16))*r(.00003737624729588589);
}
INLINE R reflect(R x,R lo,R hi){
 R v=(x-lo)/(hi-lo);
 return lo+(hi-lo)*(r(1.)-ABS(v-r(2.)*FLOOR(r(.5)*v)-r(1.)));
}
INLINE R odds(R p){return LN(p/(r(1.)-p));}
/* BG physiology. Constants with no physical attribution are sensitivity parameters. */
typedef struct {
 R npp,wood,rough,land,meanT,meanP,plants0,plants1;
} Habitat;
INLINE Habitat terrain(const R *e,const R *p){
 Habitat v;
 v.npp=e[24]*p[C_RESOURCE];v.wood=clip((e[25]-r(.5))*p[C_FOLIAGE]+r(.5));
 v.rough=e[26];v.land=e[27];v.meanT=e[28];v.meanP=e[29];
 // Two plant resource streams. Total in normalized intake units per capacity.
 R supply=p[C_CAPACITY]*v.land*POW(v.npp/r(1000.),r(.64));
 v.plants0=supply*(r(1.55)-r(1.1)*v.wood);
 v.plants1=supply*(r(.45)+r(1.1)*v.wood);
 return v;
}
typedef struct {
 R mass,logm,defense,vigil,flight,browse,speed,need,vegetation0,vegetation1;
} Herb;
INLINE Herb herbivore(const R *g,Habitat h,const R *p){
 Herb x;
 x.mass=r(1000.)*EX(g[0]);x.logm=g[0];x.defense=g[1];x.vigil=g[2];x.flight=g[3];x.browse=g[4];
 R nutrition=EX(r(.75)*x.logm);
 R bulk=r(1.)-r(.235)*x.defense;
 x.speed=p[C_PREYV]*bulk*(r(.64)+r(.79)*x.flight)*EX(-r(.132)*x.logm);
 x.need=nutrition*(r(1.)+r(.23)*sq(x.defense)+r(.17)*sq(x.vigil)+r(.24)*sq(x.flight));
 // Investment in multiple foods has a tradeoff in extraction efficiency.
 R access=(r(1.)-r(.18)*x.vigil)*(r(1.)-r(.08)*x.defense);
 R tall=EX(r(.145)*x.logm);
 R w0=access*POW(r(1.)-x.browse,r(1.25)),w1=access*POW(x.browse,r(1.25))*tall;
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
 R a=AREA_0*POW(b.b,r(1.333333333))+AREA_1*b.nl*SQ(b.b*(r(1.)+r(.588)*(b.nm-r(1.))))+
        AREA_2*POW(b.w,r(.6666666667))+AREA_3*b.tl*b.ty+AREA_4*b.al*SQ(b.am)+
        (AREA_5+AREA_7)*POW(b.w,r(.6666666667))+AREA_6*SQ(b.d*b.w);
 v.area=p[C_SURFACE]*sy*a;
 R coatR=r(.009)*b.fluff/r(.055);
 R insulated=b.cover*p[C_INSULATION];
 R cool=lerp(r(1.85),r(1.)/(r(1.)/r(1.85)+coatR),insulated);
 R warm=lerp(r(9.5),r(1.)/(r(1.)/r(9.5)+coatR),insulated);
 // W of internally dissipated power at the operating point before compensation.
 R watts=r(.78)*v.base*r(1.e6)/r(86400.);
 R hot=r(0.),cold=r(0.);
 for(int j=0;j<12;++j){
    R air=e[j]+r(1.)+r(2.2)*(r(1.)-h.wood);
    R water=e[j+12]*p[C_RAIN];
    R loss=r(36.)-air;
    R evap=v.area*(r(18.)+r(20.)*water/(water+r(55.)));
    cold+=pos(v.area*cool*loss-watts);
    hot+=pos(watts-v.area*(loss>r(0.)?warm:cool)*loss-evap);
 }
 v.cold=p[C_THERMO]*cold/(r(12.)*watts);v.hot=p[C_THERMO]*hot/(r(12.)*watts);
 R leg=b.w;
 R caud=sq(b.ty)*b.F/REF_MT;
 R torque=r(.78)*leg+r(.22)*caud;
 v.sw=(b.swing/SWING0)/(ms*sq(b.hip/HIP0));
 v.drive=torque/(b.hip/HIP0);
 v.turn=torque*ms*I0/b.yaw;
 v.bone=s*POW(b.d,r(2.5))/POW(leg,r(1.5));
 v.hip=(b.cx/CM0)/torque;
 v.neck=s*b.b*b.nl/b.nm;   // relative load, after cancellation of similar-body moment arms
 v.wear=r(.8)*sq(pos(v.bone-r(1.15)))+r(.55)*sq(pos(v.hip-r(1.16)))+r(.28)*sq(pos(v.neck-r(1.12)));
 v.risk=p[C_SUPPORT]*v.wear;
 // Mismatch penalties act on development, independently of a successful contact.
 R attachment=sq(pos(g[4]-r(.72)*g[3]-r(.60)))+r(.5)*sq(pos(ABS(g[5])+r(.48)*g[3]-r(.61)))+
         r(.65)*sq(pos(g[3]-r(.48)*g[4]-r(.35)))+r(.65)*sq(pos(g[6]-r(.40)*g[4]-r(.38)));
 v.repair=p[C_STIFFNESS]*r(.42)*attachment;
 v.neural=p[C_NEURO]*(r(.017)*sq(b.vis)+r(.015)*sq(b.olf)+p[C_MINDCOST]*(r(.065)*sq(g[19])+r(.042)*sq(g[20]))+r(.032)*sq(g[24]));
 v.delay=p[C_NEURALDELAY]*p[C_NEURO]*(p[C_MINDCOST]*(r(.062)*g[19]+r(.035)*g[20])+r(.026)*g[24]);
 v.overhead=p[C_ARMCOST]*(r(2.25)*b.pc/b.kg+r(.003)*sq(b.ar)+r(.002)*sq(b.ag))+
       r(.36)*(b.muscle/b.kg-r(.50))+r(.90)*b.coat/b.kg+r(.002)*sq(b.th)*b.cl;
 // Routine field demand with a portion reserved for locomotion charged below.
 v.daily=v.base*(r(.86)+v.neural+v.overhead+r(.83)*v.cold+r(.16)*v.hot);
 v.transport=r(90.284)*POW(r(100.)*b.hip,-r(.77))*b.kg*r(1.e-6)*(r(1.)+r(.12)*pos(v.sw-r(1.)));
 v.attention=EX(-r(.82)*v.hot-r(.16)*v.cold);
 return v;
}
typedef struct {
 R pressure,penetration,pull,fracture,wear,force,depth,scaled;
} Jaw;
INLINE Jaw tooth(Body b,Life l,Herb v,const R *p){
 Jaw j;
 R m=EX(v.logm/r(3.));
 j.depth=(r(10.)+r(18.)*v.defense)*(r(.72)+r(.28)*m);
 j.scaled=j.depth/(b.s*b.cl);
 j.pressure=pressure(b,j.depth);
 R depthcap=low(r(1.),r(37.)/j.scaled);
 // The empirical footprint is clamped. Depth beyond support is reported, not extrapolated.
 R resist=(r(42.)+r(89.)*v.defense)*p[C_SHELL];
 j.penetration=depthcap*sigmoid(r(3.15)*LN(j.pressure/resist));
 j.pull=SQ(b.hook*b.cl)*POW(b.th,-r(.22))*low(r(1.28),SQ(r(1.)/l.neck));
 j.fracture=sigmoid(r(1.75)*LN((b.bite/r(20500.))*b.th/(r(.84)+r(.45)*v.defense)));
 R stress=sq(b.b)*b.cl*(r(.60)+r(.40)*b.hook)/cb(b.th);
 j.wear=p[C_TOOTH]*(r(.32)+r(.68)*v.defense)*(r(.0014)*stress+r(.007)*sq(pos(stress-r(.84))));
 // Fraction of jaw force available to resist opening or slip, conditional on a bite.
 j.force=b.bite*p[C_PRESSURE]*(r(.042)+r(.126)*j.penetration*j.pull)/(r(1.)+r(.29)*v.defense);
 return j;
}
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
 R keep=r(.72)+r(.28)*mem;
 for(int i=0;i<4;++i)m->q[i]*=keep;
}
INLINE void remember(Memory *m,Update u,R rate){
 if(u.arm>=0)m->q[u.arm]=lerp(m->q[u.arm],u.value,rate);
}
INLINE int true_site(Stream s,int t,int j,const R *p,U iid,U mix){
 s.id=0xffffffc1u+j;
 int anchor=(blocks(s,11).a>>31)&1;
 if(p[C_FLIP]>r(.5)&&t>=TURNS/2)anchor^=1;
 return uniform(mix)<p[C_PREDICTABLE]?anchor:(int)(iid>>31);
}
INLINE void detect(Trial *w,int j,Herb v,R freq,Body b,Life l,Habitat h,const R *g,const R *p,U u){
 R smell=(r(.36)+r(.38)*h.wood)*b.olf,see=(r(.74)-r(.38)*h.wood)*b.vis;
 R cue=(smell+see)*p[C_SIGHT];
 R attention=l.attention*(r(1.)-r(.60)*g[25]*p[C_SCAV]);
 R prob=r(1.)-EX(-r(2.05)*freq*attention*cue*(r(1.12)-r(.36)*v.vigil)*EX(r(.105)*v.logm));
 R has=uniform(u)<prob?r(1.):r(0.);
 if(j==0)w->visible0=has;else w->visible1=has;
}
INLINE R relative_value(Body b,Herb v,const R *g){
 // Perceived specialization on prey/predator relative log size.
 R delta=v.logm-LN(b.kg*r(.00045));
 return (r(.74)*g[21]+r(.14))*delta-r(.17)*sq(delta)-r(.48)*v.defense-r(.25)*v.flight;
}
INLINE R best_value(Memory m,int j){return high(m.q[2*j],m.q[2*j+1]);}
INLINE Trial act(const R *g,const R *p,Habitat h,Shape geo,Body b,Life l,Memory m,Stream s,int t,
              Herb a,Herb c,R avail0,R avail1){
 Trial w={0};w.prey=-1;w.route=-1;w.pose=-1;w.micro=-1;
 Words find=blocks(s,100+8*t);
 detect(&w,0,a,avail0,b,l,h,g,p,find.a);
 detect(&w,1,c,avail1,b,l,h,g,p,find.b);
 if(w.visible0+w.visible1==r(0.))return w;
 w.stage=1;
 R choice=relative_value(b,c,g)-relative_value(b,a,g)+r(2.15)*(best_value(m,1)-best_value(m,0));
 int j=w.visible0==r(0.)?1:(w.visible1>r(0.)&&uniform(find.c)<sigmoid(choice));
 Herb v=j?c:a;w.prey=j;
 Words micro=blocks(s,101+8*t);
 int best=true_site(s,t,j,p,micro.a,micro.b);
 w.micro=best;
 // Microtopography favours one of two approaches. The cue is fallible.
 R cueacc=r(.50)+r(.085)*low(r(2.),p[C_SIGHT]*(b.vis*(r(1.)-h.wood)+b.olf*h.wood));
 int guess=best^(uniform(micro.c)>=cueacc);
 R mem=m.q[2*j+1]-m.q[2*j];
 R tactic=r(1.74)*g[23]+r(1.65)*(h.wood-r(.50))+r(.68)*h.rough+r(.38)*(2*guess-1)+r(4.4)*mem;
 int route=(uniform(find.d)<sigmoid(tactic));
 w.route=route;w.learned=m.q[2*j+route];
 R fit=(route==best?r(1.):-r(1.))*p[C_CONTRAST];
 Words sight=blocks(s,102+8*t);
 R rel=LN(v.mass/b.kg);
 R active=SQ(l.drive)*POW(l.turn,r(.21))/(r(1.)+r(.13)*pos(l.sw-r(1.)));
 R distance=(route?r(1.62):r(1.))*(r(.72)+r(.56)*uniform(sight.a));
 R feint=(route?r(.34):-r(.20))*(h.wood-r(.5));
 R lead=r(1.28)*(active-v.speed)+feint+r(.78)*fit+r(.13)-r(.53)*v.vigil-r(.38)*(distance-r(1.));
 R forecast=lead*r(.56)+r(.90)*noise(sight.b)/(b.vis*(r(1.)-h.wood)+b.olf*h.wood);
 R go=r(1.61)+r(1.95)*g[22]+r(1.18)*forecast-r(.55)*pos(rel)-r(.61)*v.defense+r(1.65)*w.learned;
 w.work=l.transport*(route?r(260.):r(75.))*(r(1.)+r(.44)*h.rough);
 w.utility=go;
 if(uniform(sight.c)>=sigmoid(go))return w;
 w.stage=2;
 w.work+=p[C_EFFORT]*l.transport*distance*(r(430.)+r(740.)*v.speed)*(r(2.1)+r(.6)*h.rough);
 w.p1=sigmoid(r(.72)+lead+r(.24)*LN(l.turn)+r(.28)*g[22]-r(.36)*pos(l.bone-r(1.)));
 if(uniform(sight.d)>=w.p1)return w;
 w.stage=3;
 Jaw bite=tooth(b,l,v,p);
 w.teeth=bite.wear;w.press=bite.pressure;w.force=bite.force;
 w.clipped=(bite.scaled>r(37.)||bite.scaled<r(1.))?r(1.):r(0.);
 w.work+=r(.012)*l.base*(r(1.)+sq(b.b));
 Words shape=blocks(s,103+8*t);
 R radius=POW(v.mass*geo.ax*geo.az*(r(3.)/(r(4.)*r(3.141592653589793)*r(950.))),r(1.)/r(3.))/b.s;
 R along=r(.85)*noise(shape.a);
 R drop=-r(.25)+r(1.10)*uniform(shape.b);
 R gap=p[C_GAP]+r(.36)*noise(shape.c)+N_SPAN*(b.nl-r(1.));
 R H=drop+radius*SQ(r(1.)-along*along)/geo.az;
 R X=gap-radius*along/geo.ax;
 R ground=b.hip/b.s-r(.48585)-p[C_CROUCH]*uniform(shape.d);
 w.eligibility=(H+radius/geo.az<=ground&&sq(gap)+sq(drop)<=sq(r(2.60)+N_SPAN*(b.nl-r(1.))))?r(1.):r(0.);
 if(w.eligibility>r(0.)){
   w.excess=(radius<r(.12)||radius>r(2.)||X<-r(.25)||X>r(4.75)||H<-r(.75)||H>r(2.75))?r(1.):r(0.);
   if(p[C_CONTACT]>r(0.)){
      int slot;
      w.score=grip_site(geo,b.al,b.ar,H,radius,X,&slot);
      w.pose=slot;
   }
 }
 R hand=pull(b,w.score)*p[C_CONTACT];
 // Required holding force is a fraction of weight along the disengagement axis.
 Words fight=blocks(s,104+8*t);
 R load=r(9.80665)*v.mass*(r(.061)+r(.047)*v.flight+r(.029)*v.defense)*(r(.78)+r(.44)*uniform(fight.a))*p[C_OPPOSE];
 w.threshold=load;
 R exert=clip(load/high(r(10.),bite.force));
 w.arm_N=hand;
 if(hand>r(0.)){
    w.contacted=r(1.);
    R loadratio=exert*b.al*SQ(r(1.)+v.defense)*SQ(v.mass/b.kg)/SQ(b.bone);
    w.harm+=p[C_ARMRISK]*(r(.004)+r(.014)*sq(loadratio)+r(.006)*sq(b.ar))*(r(.4)+r(.6)*w.score);
    w.work+=p[C_CONTACTCOST]*(r(2.2)*hand*r(1.e-6)*b.al*b.s+r(.54)*b.s*b.am);
 }
 R total=bite.force+hand;
 w.stress=load/total;
 w.p2=sigmoid(r(.34)+r(1.85)*LN(total/load)+r(.56)*LN(bite.pull)-r(.76)*pos(l.neck-r(1.))-r(.24)*v.defense);
 w.harm+=r(.014)*sq(pos(LN(w.stress)+r(.55)))+r(.008)*v.defense*SQ(v.mass/b.kg)+r(.002)*pos(l.bone-r(1.));
 if(uniform(fight.b)<w.p2){
    w.stage=4;
    // Maximum fresh intake before crowding. Edible fraction is bounded by .62.
    R edible=clip(r(.30)+r(.115)*bite.penetration+r(.105)*bite.fracture+r(.065)*low(r(1.4),bite.pull));
    R available=v.mass*low(r(.62),edible);
    R cap=p[C_MEAL]*b.kg;
    if(p[C_ACCOUNT]>r(.5)){
       cap=p[C_MEAL]*M0*POW(b.kg/M0,p[C_INTAKE_EXP])*lerp(r(1.),p[C_DAYS]/r(2.4),p[C_HANDLING_TIME]);
    }
    if(p[C_ACCOUNT]>r(1.5))w.meat=low(available,cap*(r(1.)-EX(-available/cap)));
    else w.meat=low(available,cap);
 }
 return w;
}
INLINE Update reward(Trial w,Life l,const R *p,Stream s,int t){
 Update m={-1,r(0.)};
 if(w.stage>=2){
    m.arm=w.prey*2+w.route;
    R scaled=w.meat*MEAT_MJ/(p[C_DAYS]*l.daily);
    m.value=bound(r(.84)*low(r(1.55),scaled)-r(.32)-r(.65)*w.harm-r(.38)*w.teeth-r(.76)*w.work/(p[C_DAYS]*l.daily),-r(1.),r(1.));
    if(p[C_FAKE]>r(.5)){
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
 remember(m,other,r(.52)*gain*g[24]*p[C_SOCIAL]);
}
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
 d->smallkg+=(z.prey==0)?z.meat:r(0.);
}
INLINE R reproduction(Life l,R injury,R dentistry,R adequacy,const R *p){
 R cost=p[C_HAZARD]*(injury+dentistry)*r(24.)/TURNS+l.delay+l.repair+l.risk;
 // Novel energetic return is bounded. Normalization is a model parameter.
 return p[C_FECUND]*r(4.25)*(adequacy/(r(.85)+adequacy))*EX(-cost);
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
   Memory m={{0}};Record d={0};Update none={-1,r(0.)};
   for(int t=0;t<TURNS;++t){
      fade(&m,g[20]);
      Trial w=act(g,p,land,geo,b,l,m,s,t,a,c,r(.68),r(.65));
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
/* BH. Independent cohorts, finite paired observation and shared food.
 * The host and device see the same counter coordinates and same summation tree.
 * A coordinate is [world key, local deme, demographic update, parent slot, block].
 */
#define PRED (2*CAP)
#define PREY (4*CAP)
#define SPACE (6*CAP)
#define ITEMS 38
#define BILL 16
#define HT 9
#define SCALE_Q 16384
#define RECORD 2
#ifdef __CUDACC__
 #define BLOCKLOOP(sz) int z=blockIdx.x; if(z>=sz)return;
 #define TEAM(sz) for(int ii=threadIdx.x;ii<(sz);ii+=blockDim.x)
 #define TEAMLEAD if(!threadIdx.x)
 #define COMMON __shared__
 #define LOCK __syncthreads()
 #define ADDU(x) atomicAdd(&(x),1u)
 #define WIDTH 1
 #define ECON 1
#else
 #define BLOCKLOOP(sz) for(int z=0;z<(sz);++z)
 #define TEAM(sz) for(int ii=0;ii<(sz);++ii)
 #define TEAMLEAD
 #define COMMON
 #define LOCK ((void)0)
 #define ADDU(x) (++(x))
 #define WIDTH 2
 #define ECON 0
#endif
INLINE int offset(int j){return j==0?0:(j==1?CAP:(j==2?2*CAP:4*CAP));}
INLINE int census(int j){return j<2?CAP:2*CAP;}
INLINE int lineage(int i){return (i<CAP)?0:(i<2*CAP?1:(i<4*CAP?2:3));}
INLINE R words_at(Words q,int j){return triangular(j==0?q.a:(j==1?q.b:(j==2?q.c:q.d)));}
INLINE R diet_ratio(Herb h,R a,R b){
 return (a*h.vegetation0+b*h.vegetation1)/h.need;
}
INLINE U qweight(R v){return (U)FLOOR(bound(v,r(0.),r(128.))*SCALE_Q+r(.5));}
ENTRY void start_life(const R *init,const U *pop,const U *key,const R *config,R *pool,int n){
 LOOP(n){
    int slot=i%SPACE,z=i/SPACE,k=lineage(slot),w=z/DEM;
    R *g=pool+(long long)i*NG;
    int live=slot-offset(k)<(int)pop[z*4+k];
    if(!live){
       for(int j=0;j<NG;++j)g[j]=r(0.);
    }else{
       Stream s=stream(key+2*w,z%DEM,0xffffffffu,slot);
       const R *codes=init+((w*4+k)*NG)*4;
       R breadth=config[w*NP+C_SPREAD];
       for(int j=0;j<NG;j+=4){
          Words a=blocks(s,500+j);
          for(int l=0;l<4&&l+j<NG;++l){
             const R *b=codes+(j+l)*4;
             R x=b[0];
             if(b[3]>r(0.))x=reflect(x+words_at(a,l)*b[3]*breadth,b[1],b[2]);
             g[j+l]=x;
          }
       }
    }
 }
}
typedef struct {
 const R *gene;
 Body b;
 Life l;
 Memory m;
 Stream s;
 Record acc;
 int alive;
} Agent;
INLINE void prepare_actor(Agent *u,const R *pool,int alive,const U *key,int z,int gen,int slot,const R *env,Habitat h,const R *p){
 u->alive=alive;
 u->gene=pool+(long long)(z*SPACE+slot)*NG;
 u->s=stream(key,z%DEM,gen,slot);
 if(alive){
   u->b=getbody(u->gene);
   u->l=demand(u->b,u->gene,env,h,p);
 }
}
INLINE Update hunt(Agent *a,int t,int n0,int n1,const R *prey,const R *p,Habitat env,Shape shape,
                   U *pressure,int *victim,R *claim){
 Update none={-1,r(0.)};
 if(!a->alive)return none;
 Words y=blocks(a->s,2000+t);
 int k0=draw(y.a,n0),k1=2*CAP+draw(y.b,n1);
 Herb A=herbivore(prey+(long long)k0*NG,env,p);
 Herb B=herbivore(prey+(long long)k1*NG,env,p);
 fade(&a->m,a->gene[20]);
 Trial w=act(a->gene,p,env,shape,a->b,a->l,a->m,a->s,t,A,B,(R)n0/(2*CAP),(R)n1/(2*CAP));
 score_event(&a->acc,w,t);
 if(w.stage==4){
    int target=w.prey==0?k0:k1;
    ADDU(pressure[target]);
    *victim=target;*claim=w.meat;
 }else{
    *victim=-1;*claim=r(0.);
 }
 return reward(w,a->l,p,a->s,t);
}
ENTRY void encounter(const R *genome,const U *pop,const U *keys,const R *e0,const R *pars,
 const int *grid,const R *plane,const R *poses,const R *spec,U *hits,int *victim,R *claim,
 R *report,int gen,int patches){
 LOOP(patches*PRED/WIDTH){
    int z=i/(PRED/WIDTH),slot=i%(PRED/WIDTH)*WIDTH,w=z/DEM,k=slot/CAP;
    const U *nn=pop+4*z;
    const R *p=pars+NP*w;
    const R *e=e0+NE*z;
    const R *prey=genome+(long long)(z*SPACE+PRED)*NG;
    int n0=nn[2],n1=nn[3];
    int alive=slot%CAP<(int)nn[k];
#ifndef __CUDACC__
    if(!alive)continue;
#endif
    Habitat h=terrain(e,p);
    Shape shape=build_shape(grid,plane,poses,spec);
    Agent v[WIDTH]={0};
    for(int j=0;j<WIDTH;++j){
       prepare_actor(&v[j],genome,slot%CAP+j<(int)nn[k],keys+2*w,z,gen,slot+j,e,h,p);
    }
    for(int t=0;t<TURNS;++t){
       Update q[WIDTH];
       for(int j=0;j<WIDTH;++j){
          long long r=((long long)z*TURNS+t)*PRED+slot+j;
          q[j]=hunt(&v[j],t,n0,n1,prey,p,h,shape,hits+z*PREY,victim+r,claim+r);
       }
#ifdef __CUDACC__
       Update b;
       b.arm=__shfl_xor_sync(0xffffffffu,q[0].arm,1);
       b.value=__shfl_xor_sync(0xffffffffu,q[0].value,1);
       if(v[0].alive)absorb(&v[0].m,q[0],b,v[0].gene,p);
#else
       for(int j=0;j<WIDTH;++j)if(v[j].alive)absorb(&v[j].m,q[j],q[1-j],v[j].gene,p);
#endif
    }
    for(int j=0;j<WIDTH;++j)if(v[j].alive){
       R *y=report+((long long)z*PRED+slot+j)*ITEMS;
       Life l=v[j].l;
       R need=l.daily*TURNS*p[C_DAYS]+v[j].acc.actJ;
       summary(v[j].acc,l,need,r(0.),r(0.),y);
       y[32]=l.delay+l.repair;
       y[33]=l.neural;
       y[34]=v[j].b.kg;
       y[35]=v[j].gene[25];
    }
 }
}
/* Consumer-resource accounting. Herbivore cohorts, predation tickets, scavenging. */
#define SUM3(A,B,C) { LOCK; for(int span=CAP;span>0;span>>=1){TEAM(span){(A)[ii]+=(A)[ii+span];(B)[ii]+=(B)[ii+span];(C)[ii]+=(C)[ii+span];} LOCK;} }
ENTRY void account(const R *genome,const U *pop,const R *e0,const R *pars,
   const U *hits,const int *victim,const R *claim,R *report,R *forage,
   U *weight,R *bill,int patches){
 BLOCKLOOP(patches){
   COMMON R A[PRED],B[PRED],C[PRED],credit[PREY];
   const int w=z/DEM;
   const R *p=pars+w*NP;
   const R *e=e0+z*NE;
   const U *nn=pop+4*z;
   Habitat h=terrain(e,p);
   const R *herbs=genome+(long long)(z*SPACE+PRED)*NG;
   R *temp=forage+(long long)z*PREY*HT;
   U *votes=weight+SPACE*z;
   const R herd=p[C_HERD],background=r(.010);
   TEAM(PRED){
     R x0=r(0.),x1=r(0.),loss=r(0.);
     for(int s=0;s<2;++s){
       int g=s*PRED+ii;
       R *out=temp+g*HT;
       if(ii<(int)nn[2+s]){
          Herb v=herbivore(herbs+g*NG,h,p);
          x0+=v.vegetation0;x1+=v.vegetation1;
          U k=hits[PREY*z+g];
          // Expected count of distinct victims if k strikes hit exchangeable
          // individuals in a group of size herd. Background mortality occurs first.
          R live=(k==0?r(1.):POW(r(1.)-r(1.)/herd,(R)k));
          credit[g]=(k==0?r(0.):(r(1.)-background)*herd*(r(1.)-live)/k);
          R survival=(r(1.)-background)*live;
          R removed=herd*(r(1.)-survival)*v.mass;
          loss+=removed;
          out[0]=v.mass;out[1]=survival;out[2]=k;out[3]=removed;
          out[4]=v.vegetation0;out[5]=v.vegetation1;out[6]=v.need;
       }else{
          for(int j=0;j<HT;++j)out[j]=r(0.);
          credit[g]=r(0.);
          votes[PRED+g]=0;
       }
     }
     A[ii]=x0;B[ii]=x1;C[ii]=loss;
   }
   SUM3(A,B,C)
   R grass=PRED*r(.90)*h.plants0;
   R woody=PRED*r(1.75)*h.plants1;
   R gm=grass/(r(.14)*PRED+A[0]),wm=woody/(r(.14)*PRED+B[0]);
   R loss=C[0];
   R *y=bill+BILL*z;
   TEAMLEAD{
      y[0]=grass;y[1]=woody;y[2]=gm*A[0];y[3]=wm*B[0];y[4]=loss;
      y[5]=r(.62)*loss;
   }
   LOCK;
   TEAM(PRED){
      for(int s=0;s<2;++s)if(ii<(int)nn[2+s]){
         int k=s*PRED+ii;
         R *f=temp+k*HT;
         R diet=gm*f[4]+wm*f[5];
         R food=diet/f[6];
         R cold=pos((r(3.)-h.meanT)/r(22.));
         R heat=pos((h.meanT-r(25.))/r(12.));
         R drag=r(.23)*sq(cold)*POW(f[0]/r(1800.),-r(.18))+r(.12)*sq(heat)*POW(f[0]/r(1800.),r(.18));
         R rate=f[1]*(r(.04)+r(4.35)*food/(r(.92)+food))*EX(-drag*p[C_THERMO]);
         f[7]=diet;f[8]=rate;
         votes[PRED+k]=qweight(rate);
      }
      int k=ii/CAP;
      R paid=r(0.),want=r(0.),small=r(0.);
      if(ii%CAP<(int)nn[k]){
         R *d=report+((long long)z*PRED+ii)*ITEMS;
         for(int t=0;t<TURNS;++t){
             long long ix=((long long)z*TURNS+t)*PRED+ii;
             int m=victim[ix];
             if(m>=0){
                R u=claim[ix]*credit[m];paid+=u;
                if(m<PRED)small+=u;
             }
         }
         want=p[C_SCAV]*d[35]*d[29]/MEAT_MJ;
         if(p[C_ACCOUNT]>r(.5))want=p[C_SCAV]*d[35]*p[C_BID]*TURNS*p[C_DAYS]*POW(d[34]/M0,p[C_BID_EXP]);
         d[36]=paid;d[37]=want;d[23]=small;
      }else votes[ii]=0u;
      A[ii]=paid;B[ii]=want;C[ii]=small;
   }
   SUM3(A,B,C)
   R residue=r(.62)*loss-A[0];
   // The inaccessible fraction represents spoilage and other consumers.
   R availability=low(r(1.),p[C_EXCESS]*r(.52)*pos(residue)/high(r(1.e-8),B[0]+p[C_SINK]*PRED*r(22.)*TURNS));
   TEAMLEAD{
     y[6]=A[0];y[7]=B[0];y[8]=availability*B[0];
     y[9]=residue-y[8];y[10]=C[0];y[11]=A[0]-C[0];
     y[12]=h.wood;y[13]=h.npp;y[14]=h.land;y[15]=h.meanT;
   }
   LOCK;
   TEAM(PRED){
      if(ii%CAP<(int)nn[ii/CAP]){
         R *d=report+((long long)z*PRED+ii)*ITEMS;
         d[37]*=availability;
         R taken=d[36]+d[37];
         R adequacy=taken*MEAT_MJ/d[29];
         R cost=p[C_HAZARD]*(d[8]+d[9])*r(24.)/TURNS+d[32]+d[28];
         R crowd=p[C_CROWD]*r(.12)*(nn[0]+nn[1])/CAP;
         cost+=p[C_MATURATION]*LN(d[34]/M0);
         R rate=p[C_FECUND]*r(4.25)*adequacy/(r(.85)+adequacy)*EX(-cost-crowd);
         d[30]=adequacy;d[31]=rate;
         votes[ii]=qweight(rate);
      }
   }
 }
}
/* Prefix sums within patches are exact integers. Neutral resampling retains
 * census expectation while severing parent identity from relative output. */
ENTRY void prefix_life(const U *weight,const U *pop,U *cdf,U *fertility,int n){
 LOOP(n){
    int z=i/4,k=i%4;
    int off=z*SPACE+offset(k);
    U a=0;
    for(int j=0;j<(int)pop[i];++j){
       a+=weight[off+j];
       cdf[off+j]=a;
    }
    fertility[i]=a;
 }
}
INLINE int parent_id(U u,const U *cdf,int n,U total,int neutral){
 if(neutral)return draw(u,n);
 U t=high_product(u,total);
 int i=0,j=n;
 while(i<j){
    int mid=(i+j)/2;
    if(t<cdf[mid])j=mid;
    else i=mid+1;
 }
 return i;
}
/* One block per destination and guild. Reproduction occurs in the source
 * deme, before dispersal. No parental lookup on empty source demes. */
ENTRY void recruit(const R *genome,const U *pop,const R *pars,const U *keys,
     const R *recipe,const R *mig,const U *cdf,const U *fertility,
     R *next,U *babies,U *moved,int gen,int groups){
 BLOCKLOOP(groups){
    int loc=z/4,k=z%4,w=loc/DEM,d=loc%DEM;
    const R *p=pars+w*NP;
    const R *path=mig+w*DEM*DEM;
    int cap=census(k),off=offset(k);
    R sums[DEM];
    R sum=r(0.);
    for(int j=0;j<DEM;++j){
       int donor=(w*DEM+j)*4+k;
       sum+=path[j*DEM+d]*fertility[donor];
       sums[j]=sum;
    }
    R prob=r(1.)-EX(-sum/(SCALE_Q*cap));
    COMMON U count,flow;
    TEAMLEAD{count=0u;flow=0u;}
    LOCK;
    TEAM(cap){
        Stream s=stream(keys+2*w,d,gen,off+ii);
        if(uniform(blocks(s,7001).a)<prob)ADDU(count);
    }
    LOCK;
    TEAMLEAD{babies[z]=count;}
    TEAM(cap){
       R *child=next+(long long)(loc*SPACE+off+ii)*NG;
       if(ii>=(int)count){
          // Gene values in inactive slots are never eligible for use.
          for(int j=0;j<NG;++j)child[j]=r(0.);
       }else{
          Stream s=stream(keys+2*w,d,gen,off+ii);
          Words a=blocks(s,7002);
          R u=uniform(a.a)*sum;
          int src=0;
          while(src<DEM-1&&u>=sums[src])++src;
          if(src!=d)ADDU(flow);
          int id=(w*DEM+src)*4+k;
          int go=(w*DEM+src)*SPACE+off;
          int nc=pop[id],neutral=p[C_NEUTRAL]>r(.5);
          int j0=parent_id(a.b,cdf+go,nc,fertility[id],neutral);
          int j1=parent_id(a.c,cdf+go,nc,fertility[id],neutral);
          const R *mate0=genome+(long long)(go+j0)*NG;
          const R *mate1=genome+(long long)(go+j1)*NG;
          const R *codes=recipe+((w*4+k)*NG)*4;
          U choose=uniform(blocks(s,7003).a)<p[C_LINKAGE]?0u:a.d;
          int end=k<2?NG:HQ;
          for(int j=0;j<end;j+=4){
             Words b=blocks(s,7020+j);
             for(int r0=0;r0<4&&r0+j<end;++r0){
                int a0=j+r0;
                const R *v=codes+4*a0;
                R x=((choose>>a0)&1u)?mate0[a0]:mate1[a0];
                if(v[3]>r(0.))x=reflect(x+p[C_MUT]*v[3]*words_at(b,r0),v[1],v[2]);
                child[a0]=x;
             }
          }
          for(int j=end;j<NG;++j)child[j]=r(0.);
       }
    }
    LOCK;
    TEAMLEAD{moved[z]=flow;}
 }
}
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
      R s=r(0.);
      if(j==0)s=occ;
      else if(j==1)s=moved[id];
      else if(j==2){
         R q=r(0.);
         for(int a=0;a<occ;++a)q+=sq((R)weight[start+a]/SCALE_Q);
         s=(q>r(0.))?sq((R)fertility[id]/SCALE_Q)/q:r(0.);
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
             else if(x==5)s+=g[3]>r(0.2231435513)&&g[4]>r(0.1823215568)&&g[6]>r(0.);
             else s+=g[3]< -r(0.2231435513);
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
       R taken=r(0.),harm=r(0.),kill=r(0.);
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
        R K=r(0.),feed=r(0.),removal=r(0.);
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
       out[8]=ABS(need+u[9]-u[5])/high(r(1.),u[5]);
       out[9]=ABS(B[0]-u[2]-u[3])/high(r(1.),u[2]+u[3]);
       out[10]=ABS(C[0]-u[4])/high(r(1.),u[4]);
       out[11]=pos(-u[9])+pos(u[2]-u[0])+pos(u[3]-u[1]);
       out[12]=u[5];out[13]=u[8];
    }
 }
}
