/* CM. Independent random blocks 4000..4071, reserved within the encounter.
   These fields of the settings vector were unused in CH, cf. live_approach.py. */
INLINE Passage finish_chase(Body b,Life l,Herb v,Words start,Words aimq,
                            const R *p,int route,int side){
 const double g=9.80665,rad=.017453292519943295;
 const double V=SQ(g*b.hip);
 const double spin=.58*SQ(g/b.hip)*SQ(SWING0/high(.01,b.swing/((b.kg/M0)*sq(b.s))));
 const double L=(APX_NOSE+N_SPAN*(b.nl-1.))*b.s-b.cx;
 const double h=p[C_GAIT];
 double H=1.84*EX(v.logm/3.);
 double force=.72+.56*uniform(aimq.c),speed=.8+.4*uniform(aimq.d);
 double bulk=v.speed;
 double Q=speed*SQ(g*HIP0)*bulk;
 double f=force*bulk;
 double target=.65*EX(v.logm/3.);
 const double S[32]={
     V,.18*g*l.drive,.27*g*l.drive,.27*g*l.drive,
     spin,.45*g*.521755*b.s*b.kg*l.drive/b.yaw,16.*b.muscle/b.kg,
     Q,.235*g*f,.295*g*f,.32*g*f,.68*SQ(g/H),.47*g*.19*H*f/(.23*H*H),10.*f,
     L,target,.2+4.8*uniform(start.a),1.6*(uniform(start.b)-.5),
     V*(.57+.43*uniform(start.c)),Q*(.12+.72*uniform(start.d)),
     rad*(20.+72.*uniform(aimq.a)),100.,h,p[C_ACTION]/h,.65,3.,1.,p[C_SMOOTH],1.,0.,
     rad*30.*(uniform(aimq.b)-.5),0.
 };
 const double cmd[4]={(route==2?0.:(route?1.:-1.)*rad*p[C_DISP]),1.,side?1.:-1.,3.};
 return passage(S,cmd,(int)(4./h),0,(double *)0);
}