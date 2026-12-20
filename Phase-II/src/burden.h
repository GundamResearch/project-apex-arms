/* BX3. Only the threatened part of a credited intake can be protected.
 * SI except that D is a shaft exchange in reference millimetres. */
#define POST 18
#define SHAPE_RECORD 16
#define ROW_HOLD 14
#define CONSEQ 14
INLINE int arm_shape(const R *g){
  int j=maxi(0,mini(10,(int)FLOOR(.5+(EX(g[3])-1.)*28.47233328475241)+2));
  int k=maxi(0,mini(14,(int)FLOOR(.5+g[26]/10.)+7));
  return j*15+k;
}
INLINE int query_position(int i,int shape,int load,int beta){
 return ((i*5+shape)*20+load)*3+beta;
}
typedef struct {R possible,use,performance,squeeze,normal,tor0,tor1,tor2,own,friction,angle;} Hold;
INLINE Hold affordable(Body b,int i,int shape,int kg,const R *cfg,const R *table,const R *loci){
    Hold q={0};
    int code=query_position(i,shape,kg,(int)cfg[6]);
    const R *a=table+ROW_HOLD*code;
    const R *m=loci+SHAPE_RECORD*i;
    if(a[0]<=0.||a[0]>40.*b.ar||a[13]<=0.)return q;
    q.angle=a[0];
    R mu=cfg[4],u=a[1],v=a[2],arm=b.arm_load;
    if(mu*u+v<=0.)return q;
    R mass=(20.+10.*kg);
    R fz=mass*9.80665*.5;
    R fy=1.025*fz*(u-mu*v)/(v+mu*u);
    R normal=u*fy+v*fz;
    R tangent=ABS(u*fz-v*fy);
    if(fy<=0.||normal<=0.||tangent>mu*normal)return q;
    R muscle=low(b.am,POW(b.bone,1.5));
    R grip=low(muscle,b.ag*SQ(b.am));
    R limit=650.*grip*cfg[5];
    R effort=normal/limit;
    R own=0.;
    for(int j=0;j<3;++j){
        R tau=fy*a[3+3*j]+fz*a[4+3*j]+arm*a[5+3*j];
        R cap=(j==0?360.:(j==1?189.:54.))*muscle*cfg[5];
        own=high(own,arm*m[13+j]/cap);
        effort=high(effort,ABS(tau)/cap);
        tau*=sq(sq(b.s));
        if(j==0)q.tor0=tau;
        if(j==1)q.tor1=tau;
        if(j==2)q.tor2=tau;
    }
    q.performance=high(effort,own)*b.s;
    q.own=own*b.s;q.squeeze=fy*cb(b.s);q.normal=normal*cb(b.s);q.friction=tangent/normal;
    q.possible=1.;q.use=(q.performance<=1.);
    return q;
}
INLINE void challenge(Trial *w,const R *g,Body b,Herb prey,Stream st,int t,int others,const R *cfg,
    const R *table,const R *loci,R *d){
    if(w->stage!=4)return;
    d[0]+=w->meat;
    Words z=blocks(st,11000+t),extra=blocks(st,11100+t);
    R chance=cfg[1];
    if(chance<0.)chance=1.-sq(sq(1.-(R)others/CAP));
    if(uniform(z.a)>=chance)return;
    d[1]+=1.;
    int kg=(int)cfg[2];
    if(kg==-1)kg=2+draw(z.b,6); /* 40 to 90 */
    if(kg==-2)kg=mini(19,(int)FLOOR(cfg[12]*prey.mass/(10.*cb(b.s)))-2);
    if(kg==-3)kg=draw(z.b,20);
    int shape=(int)cfg[3];
    if(shape<0)shape=draw(z.c,5);
    R portion=(20.+10.*kg)*cb(b.s);
    if(kg<0||kg>=20||portion>w->meat){
        d[2]+=1.;return;
    }
    d[3]+=portion;
    if(uniform(z.d)<cfg[7]){d[4]+=portion;return;}
    int i=arm_shape(g);
    Hold q=affordable(b,i,shape,kg,cfg,table,loci);
    d[5]+=q.possible;
    if(q.use>0.){
       d[6]+=1.;d[7]+=portion;
    }
    int volunteer=cfg[8]>.5?uniform(extra.a)<sigmoid(g[27]):1;
    int enabled=cfg[0]>.5;
    if(enabled && volunteer && q.use>0.){
        R injury=cfg[10]*(.001+.006*sq(q.performance)+.002*sq(b.ar-1.));
        R work=cfg[9]*(.54*b.s*b.am+4.e-6*q.squeeze*b.s*b.al);
        w->harm+=injury;w->work+=work;
        d[8]+=1.;d[9]+=portion;d[10]+=injury;d[11]+=work;d[12]+=q.performance;
    }else{
        w->meat-=portion;
        d[13]+=portion;
    }
}
