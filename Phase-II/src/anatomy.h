/* BE. Here and in subsequent headers, decimal constants are cast at assembly. */
typedef struct {
 R kg,cx,cy,cz,yaw,pitch,roll,swing,hip,length,bite,w,muscle,mineral,pc,coat,brain_cost_base,fmr_lo,fmr_hi,F,bone;
 R s,b,d,al,am,ar,ag,cl,th,hook,tl,ty,nl,nm,cover,fluff,vis,olf;
} Body;
INLINE R consumption(R a,R b,R mix){
 if(mix==0)return a;
 if(mix==1)return b;
 if(mix==.5)return SQ(a*b);
 return EX(lerp(LN(a),LN(b),mix));
}
INLINE Body getbody(const R *g){
 Body q;
 const R mass=EX(g[0]),s=EX(g[0]/3.),d=EX(g[2]+DESTAL*g[0]);
 const R b=EX(g[1]),al=EX(g[3]),am=EX(g[4]),ar=EX(g[5]),ag=EX(g[6]);
 const R cl=EX(g[7]),th=EX(g[8]),hook=EX(g[9]),tl=EX(g[10]),ty=EX(g[11]);
 const R fr=REF_MT/(REF_MT+(1.-REF_MT)*EX(-g[12]));
 const R nl=EX(g[13]),nm=EX(g[14]),cover=sigmoid(g[15]),fluff=EX(g[16]),vis=EX(g[17]),olf=EX(g[18]);
 const R neural=.44*(sq(vis)+sq(olf))+1.2*sq(g[19])+.70*sq(g[20])+.35*sq(g[24]);
 const R mb=((HEAD_M-DENT0-NEU0)*sq(b)+DENT0*cl*sq(th)+neural)/HEAD_M;
 const R mn=nl*b*(1.+(nm-1.)*62./NECK_M);
 const R mt=tl*sq(ty);
 const R bone=EX(.5*(g[3]+g[4])+.25*g[6]);
 const R ma=al*(4.*am+2.*bone+(ARM_M-6.)*EX(.5*g[4]+.4*g[6]))/ARM_M;
 const R pc=PECT0*EX(.6*g[3]+g[4]+.55*g[5]+.22*g[6]);
 const R coat=6.*cover*fluff;
 const R w=1.-(HEAD_M*(mb-1.)+NECK_M*(mn-1.)+TAIL_M*(mt-1.)+ARM_M*(ma-1.)+pc-PECT0+coat-FEA0)/BASE_ALLOWANCE;
 const R bt=((BODY_M-PECT0-FEA0)*w+pc+coat)/BODY_M;
 const R rh=SQ(mb),rn=SQ(mn/nl),rb=SQ(bt),ra=SQ(ma/al),rw=SQ(w),rd=SQ(w/d);
 R tx=0,ty0=0,tz=0,xx=0,yy=0,zz=0,swg=0;
 /*MOMENTS*/
 const R x=tx/M0,y=ty0/M0,z=tz/M0;
 q.kg=M0*mass;
 q.cx=s*x;q.cy=s*y;q.cz=s*z;
 const R f=mass*sq(s);
 xx-=M0*sq(x);yy-=M0*sq(y);zz-=M0*sq(z);
 q.yaw=f*(xx+yy);q.pitch=f*(xx+zz);q.roll=f*(yy+zz);q.swing=f*swg;
 q.hip=s*(HIP0+(d-1.)*LEGDIFF);
 q.length=s*(BASE_X+(nl-1.)*N_SPAN+(tl-1.)*TAIL_SPAN);
 q.bite=BITE0*sq(s*b);q.w=w;
 q.muscle=mass*(MUS_MAIN*w+120.87040791406045*sq(b)+62.*nl*b*nm+fr*TAIL_M*mt+4.*al*am+pc);
 q.mineral=mass*(150.*sq(b)+19.*nl*b+93.*mt*(1.-fr)/(1.-REF_MT)+2.*al*bone+762.*w);
 q.pc=pc*mass;q.coat=coat*mass;q.brain_cost_base=neural*mass;
 q.fmr_lo=.10916*POW(q.kg,.8149);q.fmr_hi=.8041443*POW(q.kg,.7173);
 q.F=fr;q.bone=bone;
 q.s=s;q.b=b;q.d=d;q.al=al;q.am=am;q.ar=ar;q.ag=ag;
 q.cl=cl;q.th=th;q.hook=hook;q.tl=tl;q.ty=ty;q.nl=nl;q.nm=nm;q.cover=cover;q.fluff=fluff;q.vis=vis;q.olf=olf;
 return q;
}