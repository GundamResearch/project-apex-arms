/* BP. Construct a sagittal bite pose. Effective hinge changes, not joint measurements. */
INLINE int arm_bite(R gap,R drop,R neck,R height,int mode,R *solution){
 if(mode==0)return 1;
 const R angle0=mode==1?(0.017453292519943295*20.):(mode==2?(0.017453292519943295*35.):(0.017453292519943295*50.));
 const R angle1=mode==3?(0.017453292519943295*55.):angle0;
 const R a=JAW_L1*neck,b=JAW_L2*neck;
 R x=gap-JAW_X,y=-drop-JAW_Y,s=x*x+y*y;
 if(s<=0.)return 0;
 R alpha=atan2(y,x);
 for(int v=0;v<3;++v){
     R u=v==0?APEX0_X:(v==1?APEX1_X:APEX2_X);
     R r=(v==0?APEX0_Y:(v==1?APEX1_Y:APEX2_Y))*height;
     R c=SQ(u*u+r*r),phi=atan2(r,u)-JAW_1;
     for(int j=0;j<11;++j){
         R bend=angle1*((R)j/5.-1.);
         R ang=JAW_1-JAW_0+bend;
         R dx=a+b*cos(ang),dy=b*sin(ang);
         R ll=dx*dx+dy*dy,base=SQ(ll);
         R w=(s-ll-c*c)/(2.*base*c);
         if(ABS(w)>1.)continue;
         R local=atan2(dy,dx);
         R oa=acos(w);
         for(int side=0;side<2;++side){
            R rel=side?oa:-oa;
            R distal=local+rel-ang-phi;
            if(ABS(distal)>angle0)continue;
            R pose=alpha-local-atan2(c*sin(rel),base+c*w);
            R tilt=pose-JAW_0;
            if(ABS(tilt)>angle0)continue;
            solution[0]=(R)v;solution[1]=tilt;solution[2]=bend;solution[3]=distal;
            return 1;
         }
     }
 }
 return 0;
}
