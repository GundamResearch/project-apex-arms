/* BP4. Sufficient bony clearance in projection, exact 3-D contact opportunities.
 * H > 0 if shoulder is above target centre. Everything in scale-free metres.
 */
typedef struct {R x,y;} Point;
typedef struct {R x,y,c,s,h,ax,az,floor;} Transform;
typedef struct {int level,tooth,bend,side,lowtooth,lower;R angle_c,angle_s,vx,vy;} Guard;
INLINE Point map2(Transform a,const R *p){
 R u=p[0],v=p[1]*a.h;
 Point result={a.x+u*a.c-v*a.s,a.y+v*a.c+u*a.s};
 return result;
}
INLINE R distance_sq(R x,R y,R a,R b){
 R f=a-x,g=b-y;
 R t=clip(-(x*f+y*g)/high(1.e-30,f*f+g*g));
 return sq(x+t*f)+sq(y+t*g);
}
INLINE R joint_gap(Transform a,const R *shape,int n,R stop,R extra){
 // Return nonpositive margin for overlap. Hull has counter-clockwise winding.
 Point l=map2(a,shape+2*(n-1));
 R u=l.x*a.ax,v=l.y*a.az;
 R worst=r(1.e9);
 int outside=0;
 for(int j=0;j<n;++j){
    Point p=map2(a,shape+2*j);
    R x=p.x*a.ax,y=p.y*a.az;
    if(p.y<a.floor+extra)return -1.;
    if(u*y-v*x<0.)outside=1;
    R d=distance_sq(u,v,x,y);
    if(d<sq(stop))return -1.;
    worst=low(worst,d);
    u=x;v=y;
 }
 if(!outside)return -1.;
 return SQ(worst);
}
INLINE R tooth_delta(Transform t,const R *p,R radius){
 R dx=p[0],dy=p[2]*t.h;
 return sq((t.x+t.c*dx-t.s*dy)*t.ax)+sq((t.y+t.c*dy+t.s*dx)*t.az)+sq(t.h*p[1])-sq(radius);
}
INLINE int enter_check(Transform u,Transform v,R r0){
 for(int j=0;j<N_TIPS;++j){
    const R *b=lower_tips[j];
    if(tooth_delta(v,b,r0)<=0.&&tooth_delta(u,b,r0)>0.)return j;
 }
 return -1;
}
INLINE int path_check(Transform h,R needle,R r0,R pad,R pivot_x,R pivot_y,int *angle,int *tooth,int need){
 Point pivot={h.x+h.c*pivot_x-h.s*pivot_y*h.h,h.y+h.s*pivot_x+h.c*pivot_y*h.h};
 Transform a={pivot.x,pivot.y,h.c,h.s,h.h,h.ax,h.az,h.floor},last=a;
 R factor=high(1.,high(h.ax,h.az));
 R swing=MOVEMENT*high(1.,h.h);
 R endpoint=needle+factor*swing;
 int grade=2,prev=0,seen=1;
 for(int j=0;j<N_GAPES;++j){
    a.c=h.c*gapes[j][0]-h.s*gapes[j][1];
    a.s=h.s*gapes[j][0]+h.c*gapes[j][1];
    R d=joint_gap(a,&lower_outline[0][0],N_LOWER,needle,pad);
    int clear=(d>0.);
    if(clear&&grade<3){
       *angle=j;grade=3;
       if(need<=3)return grade;
    }
    int full=d>endpoint;
    if(full){
      // Include the relative-to-ground displacement margin during the exposure.
      for(int k=0;k<N_LOWER;++k){
         Point q=map2(a,lower_outline[k]);
         if(q.y<h.floor+pad+swing){full=0;break;}
      }
    }
    seen=seen&&full;
    if(prev && full){
       int k=enter_check(last,a,r0);
       if(k>=0){
          if(grade<4||seen){*angle=j;*tooth=k;grade=seen?5:4;}
          if(grade>=need||!seen)return grade;
       }
    }
    prev=full;last=a;
 }
 return grade;
}
INLINE Guard articulation(const R *v,int mode,R pad,int need){
 Guard best={0,-1,-1,-1,-1,-1,0.,0.,0.,0.};
 R gap=v[0],X=v[2],H=v[3],radius=v[4],nl=v[5],h=v[6],ax=v[7],az=v[8],ground=v[9];
 R x=gap-JAW_X,dx=gap-X,rem=sq(radius)-sq(dx*ax);
 R limit=jawlim[mode-1];
 R needle=radius+pad*high(1.,high(ax,az));
 for(int i=0;i<15;++i){
   R yy=rem-sq(upper_y[i]*h);
   if(yy<0.)continue;
   R dz=SQ(yy)/az;
   R y=dz-H-JAW_Y,s=x*x+y*y;
   if(s<=0.)continue;
   R u=dental[i][0],w=dental[i][1]*h,c2=u*u+w*w;
   for(int j=0;j<21;++j){
      const R *row=jawlink[(mode-1)*21+j];
      R t=nl*row[0];
      R J=x*row[1]+y*row[2],K=y*row[1]-x*row[2];
      R cw=(s-t*t-c2)*(.5/t);
      R disc=c2-cw*cw;
      if(disc<0.)continue;
      R ca=u*row[3]-w*row[4],sa=u*row[4]+w*row[3];
      R sn=SQ(disc);
      R p=J*(t+cw)-limit*s,q=cw*ca-limit*c2;
      for(int side=-1;side<=1;side+=2){
        R ss=side*sn;
        if(p+ss*K<0.||q+ss*sa<0.)continue;
        R abx=(x*(t+cw)+y*ss)/s;
        R aby=(y*(t+cw)-x*ss)/s;
        R tx=x-t*abx,ty=y-t*aby;
        R C=(tx*u+ty*w)/c2,S=(ty*u-tx*w)/c2;
        Transform a={dx-tx,dz-ty,C,S,h,ax,az,H-ground};
        int grade=1,k=-1,n=-1;
        if(need>=2 && joint_gap(a,&upper_outline[0][0],N_UPPER,needle,pad)>0.){
           grade=2;
           if(need>=3)grade=path_check(a,needle,radius,pad,PIN_X,PIN_Y,&k,&n,need);
        }
        if(grade>best.level){
            best.level=grade;best.tooth=i;best.bend=j;best.side=side;best.lowtooth=n;best.lower=k;
            best.angle_c=C;best.angle_s=S;best.vx=a.x;best.vy=a.y;
            if(grade>=need)return best;
        }
      }
   }
 }
 return best;
}
ENTRY void articulate(const R *input,int mode,R *out,const R *extra,int n){
 LOOP(n){
    Guard b=articulation(input+i*10,mode,extra[0],5);
    R *q=out+i*10;
    q[0]=b.level;q[1]=b.tooth;q[2]=b.bend;q[3]=b.side;
    q[4]=b.lowtooth;q[5]=b.lower;
    q[6]=b.angle_c;q[7]=b.angle_s;q[8]=b.vx;q[9]=b.vy;
 }
}
