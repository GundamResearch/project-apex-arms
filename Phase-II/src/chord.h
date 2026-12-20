/* Arc interpolation certificate. Angles in radians throughout.
 * u is the direction from target centre to the closest point of this polygon
 * in the transformed metric. p and floor are endpoint separations.
 */
typedef struct {R x,y,d,ground;} Support;
INLINE Support lower_support(Transform a,R cut,R pad){
 Point initial=map2(a,lower_outline[N_LOWER-1]);
 R u=initial.x*a.ax,v=initial.y*a.az;
 Support out={0.,0.,-1.,1.e6};
 R best=1.e20;
 int outside=0;
 for(int j=0;j<N_LOWER;++j){
    Point p=map2(a,lower_outline[j]);
    R x=p.x*a.ax,y=p.y*a.az;
    out.ground=low(out.ground,p.y-a.floor);
    if(out.ground<pad)return out;
    if(u*y-v*x<0.)outside=1;
    R f=x-u,g=y-v;
    R t=clip(-(u*f+v*g)/high(1.e-27,f*f+g*g));
    R X=u+t*f,Y=v+t*g,d=sq(X)+sq(Y);
    if(d<sq(cut))return out;
    if(d<best){out.x=X;out.y=Y;best=d;}
    u=x;v=y;
 }
 if(!outside)return out;
 out.d=SQ(best);out.x/=out.d;out.y/=out.d;
 return out;
}
INLINE int lower_plane(Transform a,Support n,R cut){
 if(n.d<cut)return 0;
 for(int j=0;j<N_LOWER;++j){
    Point v=map2(a,lower_outline[j]);
    if(n.x*v.x*a.ax+n.y*v.y*a.az<cut)return 0;
 }
 return 1;
}
INLINE int chord_clear(Transform a,Transform b,Support P,Support Q,R angle,R needle,R pad){
 R e=1.e-9+ARM_RADIUS*high(1.,a.h)*sq(angle)*.125;
 R bound0=needle+high(a.ax,a.az)*e;
 if(low(P.ground,Q.ground)<pad+e||low(P.d,Q.d)<bound0)return 0;
 return lower_plane(a,Q,bound0)||lower_plane(b,P,bound0);
}
INLINE int intersects(Transform a,R radius){
 for(int u=0;u<N_TIPS;++u)if(tooth_delta(a,lower_tips[u],radius)<=0.)return u;
 return -1;
}
INLINE Transform close_at(Transform h,Point pivot,R c,R s){
 Transform a={pivot.x,pivot.y,h.c*c-h.s*s,h.s*c+h.c*s,h.h,h.ax,h.az,h.floor};
 return a;
}
INLINE int path_check(Transform h,R needle,R r0,R pad,R pivot_x,R pivot_y,R *angle,int *tooth,int need){
 Point pivot={h.x+h.c*pivot_x-h.s*pivot_y*h.h,h.y+h.s*pivot_x+h.c*pivot_y*h.h};
 Transform a=close_at(h,pivot,gapes[0][0],gapes[0][1]);
 Support P=lower_support(a,needle,pad);
 if(P.d<0.)return 2;
 *angle=FIRST_GAPE;
 if(need<=3||intersects(a,r0)>=0)return 3;
 if(need<=4)return 4;
 for(int k=1;k<N_GAPES;++k){
    Transform b=close_at(h,pivot,gapes[k][0],gapes[k][1]);
    int hit=intersects(b,r0);
    R span=DELTA_GAPE;
    if(hit>=0){
       R low_t=0.,high_t=DELTA_GAPE;
       R initial=FIRST_GAPE+(k-1)*DELTA_GAPE;
       for(int l=0;l<36;++l){
          R r1=.5*(low_t+high_t);
          Transform t=close_at(h,pivot,cos(initial+r1),sin(initial+r1));
          int tip=intersects(t,r0);
          if(tip<0)low_t=r1;
          else{hit=tip;b=t;high_t=r1;}
       }
       span=high_t;
    }
    Support Q=lower_support(b,needle,pad);
    if(Q.d<0.||!chord_clear(a,b,P,Q,span,needle,pad))return 4;
    if(hit>=0){
       *angle=FIRST_GAPE+(k-1)*DELTA_GAPE+span;
       *tooth=hit;
       return 5;
    }
    a=b;P=Q;
 }
 return 4;
}
