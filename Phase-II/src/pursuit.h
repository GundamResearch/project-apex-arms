/* CL. Planar motion with acceleration, angular-rate and yaw-moment bounds.
 * FP64, no variable solver tolerance for choosing a route. Input in SI units.
 * Coefficients hold for one controller update, not one animal stride.
 */
#define NDYN 32
#define LOGP 16
typedef struct {double x,y;} Pt;
typedef struct {Pt p;double psi,v,w;} State;
typedef struct {double a,b,combined,rate,surge;} Driver;
typedef struct {double lower,upper,first,work,brake,yaw,spin,maxload,maxrate,maxpower,composite;int refine,ambiguous,hit;} Passage;
INLINE Pt where(State f,double L){
 Pt a={f.p.x+L*cos(f.psi),f.p.y+L*sin(f.psi)};return a;
}
INLINE Pt diffxy(Pt a,Pt b){Pt y={a.x-b.x,a.y-b.y};return y;}
INLINE double aim(Pt a){return atan2(a.y,a.x);}
INLINE double phase(double x){
 if(x>3.141592653589793)x-=6.283185307179586;
 if(x< -3.141592653589793)x+=6.283185307179586;
 return x;
}
INLINE double chord(Pt x,Pt y,double *t){
 Pt u=diffxy(y,x);
 double n=sq(u.x)+sq(u.y);
 *t=n>0.?clip(-(x.x*u.x+x.y*u.y)/n):0.;
 return SQ(sq(x.x+*t*u.x)+sq(x.y+*t*u.y));
}
INLINE void arcadd(Pt *q,State x,Driver u,double t,double w){
 double a=x.psi+t*(x.w+.5*u.b*t);
 double length=w*(x.v+t*u.a);
 q->x+=length*cos(a);q->y+=length*sin(a);
}
INLINE State advance(State x,Driver u,double t){
 State y=x;
 /* Four point Gauss Legendre for displacement. Speed, heading and
    yaw are exact polynomials on the commanded interval. */
 int n=t>.125?2:1;
 double delta=t/n;
 for(int j=0;j<n;j++){
    arcadd(&y.p,x,u,delta*(j+.06943184420297371),delta*.17392742256872692);
    arcadd(&y.p,x,u,delta*(j+.33000947820757187),delta*.32607257743127307);
    arcadd(&y.p,x,u,delta*(j+.6699905217924281),delta*.32607257743127307);
    arcadd(&y.p,x,u,delta*(j+.9305681557970263),delta*.17392742256872692);
 }
 y.psi=phase(x.psi+t*(x.w+.5*u.b*t));
 y.w=x.w+t*u.b;y.v=pos(x.v+t*u.a);
 return y;
}
INLINE Driver steer(State x,const double *m,double angle,double pace,double h,int law,double response){
 /* m=(speed, forward, deceleration, lateral, yaw rate, angular acceleration,
       mass-specific positive power). law=0 ellipse, 1 independent, 2 shared moment. */
 const double V=m[0],A=m[1],D=m[2],B=m[3],W=m[4],Y=m[5],P=m[6];
 double error=phase(angle-x.psi),desired=low(response*ABS(error),SQ(2.*Y*ABS(error)));
 double lim=low(W,(law==2?.9:1.)*B/high(x.v,1.e-10));
 double target=(error>0.?1.:-1.)*low(desired,lim);
 double delta=bound(target-x.w,-Y*h,Y*h);
 double w=high(ABS(x.w),ABS(x.w+delta));
 if(law==2){
    double limit=.95*Y*h*SQ(pos(1.-sq(w*x.v/B)));
    delta=bound(delta,-limit,limit);
    w=high(ABS(x.w),ABS(x.w+delta));
 }
 double beta=delta/h;
 double q=law==2?pos(1.-sq(beta/Y)):1.;
 double z=w/B;
 double slack=pos(q-sq(z*x.v));
 /* Avoid square-root amplification of roundoff at force saturation. */
 if(slack<1.e-12)slack=0.;
 double a;
 if(pace*V<x.v){
    double allowed=law==1?D:D*SQ(slack);
    a=high(-allowed,(pace*V-x.v)/h);
 }else{
    double tangent=A;
    if(law!=1){
       double b1=sq(z)*h*x.v;
       tangent=slack>0.?slack/(SQ(sq(b1)+(sq(z*h)+1./sq(A))*slack)+b1):0.;
    }
    double turn=law==2?.9:1.;
    double rot=(w>0.?pos(turn/z-x.v)/h:A);
    double power=2.*P/(SQ(sq(x.v)+4.*P*h)+x.v);
    a=low(low(tangent,rot),low(power,(pace*V-x.v)/h));
 }
 double vmax=high(x.v,x.v+a*h);
 double side=z*vmax,j=a>=0.?a/A:-a/D;
 Driver u;
 u.a=a;u.b=beta;
 u.combined=law==1?high(j,side):SQ(sq(j)+sq(side)+(law==2?sq(beta/Y):0.));
 u.rate=high(w/W,ABS(beta)/Y);
 u.surge=high(pos(a)*vmax/P,vmax/V);
 return u;
}
INLINE void register_limits(Passage *d,Driver a){
 d->maxload=high(a.combined,d->maxload);
 d->maxrate=high(a.rate,d->maxrate);
 d->maxpower=high(a.surge,d->maxpower);
}
INLINE void closest(Passage *d,State p,State q,State e,State f,Driver u,Driver a,
                    double h,double L,double radius,double start,int level){
 Pt x=diffxy(where(p,L),q.p),y=diffxy(where(e,L),f.p);
 double time;
 double z=chord(x,y,&time);
 double w=high(ABS(p.w),ABS(e.w)),v=high(ABS(q.w),ABS(f.w));
 double curvature=SQ(sq(u.a)+sq(w*high(p.v,e.v)))+SQ(sq(a.a)+sq(v*high(q.v,f.v)))+L*(sq(w)+ABS(u.b));
 double roundguard=1.e-7;
 double error=h*h*curvature/8.+roundguard;
 if(z-error>radius||level==0){
    d->lower=low(d->lower,pos(z-error));
    d->upper=low(d->upper,z+error);
    if(z+error<=radius&&!d->hit){d->first=start+h*time;d->hit=1;}
    if(z-error<=radius&&z+error>radius)d->ambiguous++;
    return;
 }
 /* An initial broad-phase intersection. Refine the swept chord using
    exact control polynomials evaluated from the start state, no feedback. */
 d->refine++;
 for(int pass=0;pass<3;++pass){
    int portions=(pass==0?8:(pass==1?64:512));
    double a0=(error-roundguard)/(portions*portions)+roundguard;
    double first=1.e10,nearby=1.e10;
    Pt r0=x;
    for(int k=1;k<=portions;++k){
        double t=h*k/portions;
        Pt r1=k==portions?y:diffxy(where(advance(p,u,t),L),advance(q,a,t).p);
        double b=chord(r0,r1,&time);
        if(b+a0<=radius&&first>1.e9)first=start+h*(k-1.+time)/portions;
        nearby=low(nearby,b);
        r0=r1;
    }
    if(nearby-a0>radius||nearby+a0<=radius||pass>=level-1){
        d->lower=low(d->lower,pos(nearby-a0));
        d->upper=low(d->upper,nearby+a0);
        if(nearby+a0<=radius&&!d->hit){d->hit=1;d->first=first;}
        if(nearby-a0<=radius&&nearby+a0>radius)d->ambiguous++;
        return;
    }
 }
}
INLINE void site_log(double *d,State p,State q,Driver a,Driver b,double L,double step){
 d[0]=step;d[1]=p.p.x;d[2]=p.p.y;d[3]=p.psi;d[4]=p.v;d[5]=p.w;
 d[6]=q.p.x;d[7]=q.p.y;d[8]=q.psi;d[9]=q.v;d[10]=q.w;
 d[11]=a.a;d[12]=a.b;d[13]=b.a;d[14]=b.b;
 Pt y=diffxy(where(p,L),q.p);
 d[15]=SQ(sq(y.x)+sq(y.y));
}
INLINE Passage passage(const double *m,const double *cmd,int steps,int logging,double *history){
 /* m[14:32] reach, radius, longitudinal clearance, lateral offset,
    hunter/prey initial speed, escape bearing, reversal time, step,
    delay steps, lead time, feedback rate, response rule, effort law,
    prey pace, jaw swivel reserved at zero, initial prey heading, turn braking */
 double L=m[14],rad=m[15],h=m[22];
 int lag=(int)m[23],rule=(int)m[26],law=(int)m[27];
 State P={{0.,0.},0.,m[18],0.};
 State Q={{L+rad+m[16],m[17]},m[30],m[19],0.};
 State seen=Q;
 Passage d={0};d.lower=1.e8;d.upper=1.e8;d.first=-1.;
 double guess=cmd[0],pace=cmd[1],escape=cmd[2]*m[20];
 int level=(int)cmd[3];
 double init=aim(Q.p);int completed=0;
 for(int i=0;i<steps;++i){
   double t=i*h;
   double target=init+guess,desired=pace;
   if(i>=lag){
      /* Delay=0 gives current position. No instantaneous access to the chosen sign. */
      State y=lag?seen:Q;
      double ahead=rule==0?0.:h*lag+m[24];
      if(rule==2){
         Pt dx=diffxy(y.p,P.p);
         double distance=SQ(sq(dx.x)+sq(dx.y));
         ahead=h*lag+low(m[24],pos(distance-L)/high(.5,P.v));
      }
      Pt current=where(y,ahead*y.v);
      target=aim(diffxy(current,P.p));
      desired=1.-m[31]*clip(ABS(phase(target-P.psi))/1.57);
   }
   double direction=t<m[21]?escape:-escape;
   Driver a=steer(P,m,target,desired,h,law,m[25]);
   Driver b=steer(Q,m+7,direction,m[28],h,law,m[25]);
   if(logging)site_log(history+LOGP*i,P,Q,a,b,L,t);
   register_limits(&d,a);register_limits(&d,b);
   State u=advance(P,a,h),v=advance(Q,b,h);
   closest(&d,P,Q,u,v,a,b,h,L,rad,t,level);
   double sv=.5*(sq(u.v)-sq(P.v)),yaw=.5*(sq(u.w)-sq(P.w));
   d.work+=pos(sv);d.brake+=pos(-sv);
   if(P.w*u.w<0.){d.yaw+=.5*sq(u.w);d.spin+=.5*sq(P.w);}
   else{d.yaw+=pos(yaw);d.spin+=pos(-yaw);}
   if(lag&&i>=lag){
      Driver c=steer(seen,m+7,(i-lag)*h<m[21]?escape:-escape,m[28],h,law,m[25]);
      seen=advance(seen,c,h);
   }
   P=u;Q=v;completed=i+1;
   if(d.hit)break;
 }
 if(logging){
    Driver noop={0};
    site_log(history+LOGP*completed,P,Q,noop,noop,L,completed*h);
 }
 return d;
}
ENTRY void pursue(const double *args,const double *choices,int menu,int steps,
        double *out,int record,double *history,int jobs){
 LOOP(jobs){
    int j=i%menu;
    double *t=record?history+(long long)i*(steps+1)*LOGP:history;
    Passage d=passage(args+(long long)(i/menu)*NDYN,choices+4*j,steps,record,t);
    double *y=out+(long long)i*13;
    y[0]=d.hit;y[1]=d.lower;y[2]=d.upper;y[3]=d.first;
    y[4]=d.work;y[5]=d.brake;y[6]=d.yaw;y[7]=d.spin;
    y[8]=d.maxload;y[9]=d.maxrate;y[10]=d.maxpower;y[11]=d.refine;
    y[12]=(!d.hit&&d.ambiguous>0)?1.:0.;
 }
}
