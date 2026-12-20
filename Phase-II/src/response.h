/* CU. Independent score substitutions. Response as a function of a conditional penetration. */
typedef struct {R p,harm,arm_harm,meal,force;} Reaction;
INLINE Reaction response(Body b,Life l,Herb v,R score,Jaw bite,R load,R hand,const R *p){
 Reaction y;
 y.force=bite.force;
 R exert=clip(load/high(r(10.),bite.force));
 y.arm_harm=0.;
 if(hand>r(0.)){
    R loadratio=exert*b.al*SQ(r(1.)+v.defense)*SQ(v.mass/b.kg)/SQ(b.bone);
    y.arm_harm=p[C_ARMRISK]*(r(.004)+r(.014)*sq(loadratio)+r(.006)*sq(b.ar))*(r(.4)+r(.6)*score);
 }
 R total=bite.force+hand;
 R stress=load/total;
 y.p=sigmoid(r(.34)+r(1.85)*LN(total/load)+r(.56)*LN(bite.pull)-r(.76)*pos(l.neck-r(1.))-r(.24)*v.defense);
 y.harm=y.arm_harm;
 y.harm+=r(.014)*sq(pos(LN(stress)+r(.55)))+r(.008)*v.defense*SQ(v.mass/b.kg)+r(.002)*pos(l.bone-r(1.));
 R edible=clip(r(.30)+r(.115)*bite.penetration+r(.105)*bite.fracture+r(.065)*low(r(1.4),bite.pull));
 R available=v.mass*low(r(.62),edible);
 R cap=p[C_MEAL]*b.kg;
 if(p[C_ACCOUNT]>r(.5)){
    cap=p[C_MEAL]*M0*POW(b.kg/M0,p[C_INTAKE_EXP])*lerp(r(1.),p[C_DAYS]/r(2.4),p[C_HANDLING_TIME]);
 }
 if(p[C_ACCOUNT]>r(1.5))y.meal=low(available,cap*(r(1.)-EX(-available/cap)));
 else y.meal=low(available,cap);
 return y;
}
ENTRY void reaction_check(const R *in,R *out,int n){
 LOOP(n){
    const R *x=in+16*i;R *y=out+5*i;
    Body b;b.kg=x[0];b.al=x[1];b.ar=x[2];b.bone=x[3];
    Life l;l.bone=x[3];l.neck=x[4];Herb v;v.mass=x[5];v.defense=x[6];
    Jaw bite;bite.force=x[7];bite.pull=x[8];bite.penetration=x[9];bite.fracture=x[10];
    R par[NP];par[C_ARMRISK]=x[14];par[C_MEAL]=x[15];par[C_ACCOUNT]=1.;
    par[C_INTAKE_EXP]=.75;par[C_HANDLING_TIME]=0.;par[C_DAYS]=4.8;
    Reaction r0=response(b,l,v,x[11],bite,x[12],x[13],par);
    y[0]=r0.p;y[1]=r0.harm;y[2]=r0.arm_harm;y[3]=r0.meal;y[4]=r0.force;
 }
}
