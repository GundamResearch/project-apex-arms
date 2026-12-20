/* BT. Finite, compression-only symmetric grasp with circular friction and three
 * hand torques. Variables for a pair are twice the positive-side physical
 * reactions in units of reference load. See protocol/80_projection.md.
 * All answers are buffered. Unknown means send to the original 3-D solver. */
#ifdef __CUDACC__
#define BT_NI __device__ __noinline__
#else
#define BT_NI static
#endif
#define BT_N 32
#define BT_MAX 2.4
typedef struct {R x,z;} P2;
typedef struct {R x,y,z;} P3;
typedef struct {P2 a; R b;} Line2;
typedef struct {P3 a; R b;} Line3;
typedef struct {P2 p; P3 n; R c;} Fric;
typedef struct {R hi,lo,gp,gm;} Ends;
typedef struct {R z; P2 a;} Affine;
typedef struct {
  Fric e[3];
  Line3 joint[3];
  P2 u,v;
  Affine b[2],a;
  R mu;
} LoadBT;
INLINE P2 xv(R x,R z){P2 q={x,z};return q;}
INLINE P3 xyv(R x,R y,R z){P3 q={x,y,z};return q;}
INLINE P2 xz(P3 a){return xv(a.x,a.z);}
INLINE R prod(P2 a,P2 b){return a.x*b.x+a.z*b.z;}
INLINE R pr3(P3 a,P3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
INLINE R len2(P2 a){return SQ(prod(a,a));}
INLINE P2 mul2(P2 a,R s){return xv(a.x*s,a.z*s);}
INLINE P2 inc2(P2 a,P2 b){return xv(a.x+b.x,a.z+b.z);}
INLINE P2 sub2(P2 a,P2 b){return xv(a.x-b.x,a.z-b.z);}
INLINE P3 mul3(P3 a,R s){return xyv(a.x*s,a.y*s,a.z*s);}
INLINE R det2(P2 a,P2 b){return a.x*b.z-a.z*b.x;}
INLINE P2 rot2(P2 a){return xv(-a.z,a.x);}
INLINE Line2 plane(P2 w,R b){Line2 a={w,b};return a;}
INLINE R value(Affine y,P2 p){return y.z+prod(y.a,p);}
INLINE R support(Fric e,P2 d,R mu){
    R s=prod(xz(e.n),d);
    return e.c*pos(s+mu*SQ(pos(prod(d,d)-s*s)));
}
/* Support in direction s*u for a fixed v component (per unit of cap).
 * Slopes are merely suggestions for dual planes, recalculated from support. */
INLINE void endpoint(R nx,R ny,R nz,R mu,R t,R *maximum,R *slope){
    R d=1.-nz*nz,w=t-nz;
    R a=mu*mu*d-w*w;
    R best=-1.e18,s=0.;
    if(a>=-1.e-13 && d>1.e-16){
       R r0=SQ(pos(a));
       best=nx+(ABS(ny)*r0-nx*nz*w)/d;
       s=(-nx*nz-ABS(ny)*w/high(r0,1.e-13))/d;
    }
    R h=nx*nx+nz*nz,q=h-sq(mu*ny);
    if(q>0.){
       R g=q/h,k=mu*SQ(q)/h;
       for(int sign=-1;sign<=1;sign+=2){
           R x=nx*g-sign*k*nz,z=nz*g+sign*k*nx;
           if(ABS(z)<1.e-16)continue;
           R ratio=t/z;
           if(ratio>=-1.e-15 && ratio<=1.+1.e-14 && ratio*x>best){
               best=ratio*x;s=x/z;
           }
       }
    }
    if(t==0. && best<0.){best=0.;s=0.;}
    *maximum=best;*slope=s;
}
INLINE Ends section(Fric e,P2 u,P2 v,R t,R mu){
    R x=prod(xz(e.n),u),y=e.n.y,z=prod(xz(e.n),v);
    Ends a;
    endpoint(x,y,z,mu,t/e.c,&a.hi,&a.gp);
    endpoint(-x,y,z,mu,t/e.c,&a.lo,&a.gm);
    a.hi*=e.c;a.lo*=-e.c;
    return a;
}
/* Bound y (lateral force) by the cap, actuator moments, and norm. Find y with
 * minimum circular cone violation. When this fails return a valid 2-D cut. */
INLINE void ybound(Line3 c,P2 p,R *lo,R *hi,Line3 *lc,Line3 *hc){
    R b=c.b-prod(xz(c.a),p);
    if(c.a.y<0.&&b<(*lo)*c.a.y){*lo=b/c.a.y;*lc=c;}
    if(c.a.y>0.&&b<(*hi)*c.a.y){*hi=b/c.a.y;*hc=c;}
}
INLINE Line2 combine_y(Line3 a,Line3 b,R cap){
    R u=ABS(b.a.y),v=ABS(a.a.y);
    R err=ABS(u*a.a.y+v*b.a.y)*cap;
    return plane(inc2(mul2(xz(a.a),u),mul2(xz(b.a),v)),u*a.b+v*b.b+err);
}
INLINE R best_y(P2 h,R sy,R lo,R hi){
    R q=1.-sy*sy;
    if(q<=0.)return sy>=0.?hi:lo;
    return bound(len2(h)*sy/SQ(q),lo,hi);
}
INLINE int valid3(P3 f,Fric e,R mu){
    R n=pr3(f,e.n);
    return n>=-1.e-10 && n<e.c+1.e-10 && SQ(pr3(f,f))<=SQ(1.+mu*mu)*n+2.e-10;
}
INLINE int lift_tooth(P2 p,Fric e,R mu,P3 *out){
    R a=SQ(1.+mu*mu);
    R lo=-e.c*a,hi=-lo;
    R t=e.c-prod(p,xz(e.n));
    if(e.n.y>0.)hi=low(hi,t/e.n.y);
    if(e.n.y<0.)lo=high(lo,t/e.n.y);
    R y=best_y(p,e.n.y*a,lo,hi);
    *out=xyv(p.x,y,p.z);
    return valid3(*out,e,mu);
}
INLINE int hand_cut(const LoadBT *g,P2 p,P3 *out,Line2 *cut){
    Fric e=g->e[2];
    R a=SQ(1.+g->mu*g->mu),cap=a*e.c;
    R lo=-cap,hi=cap;
    Line3 lc={{0.,-1.,0.},cap},hc={{0.,1.,0.},cap};
    for(int i=-1;i<3;++i){
        Line3 u;
        if(i<0){u.a=e.n;u.b=e.c;}
        else u=g->joint[i];
        for(int k=0;k<(i<0?1:2);++k){
            if(u.a.y==0. && prod(xz(u.a),p)>u.b){
               *cut=plane(xz(u.a),u.b);return 0;
            }
            ybound(u,p,&lo,&hi,&lc,&hc);
            u.a=mul3(u.a,-1.);
        }
    }
    if(lo>hi){*cut=combine_y(lc,hc,cap);return 0;}
    R y=best_y(p,e.n.y*a,lo,hi);
    P3 f=xyv(p.x,y,p.z);R size=SQ(pr3(f,f));
    if(size>a*pr3(f,e.n)+1.e-12){
        Line3 face={{f.x/size-a*e.n.x,y/size-a*e.n.y,f.z/size-a*e.n.z},0.};
        if(ABS(face.a.y)<1.e-13)*cut=plane(xz(face.a),cap*ABS(face.a.y));
        else *cut=combine_y(face,face.a.y>0.?lc:hc,cap);
        return 0;
    }
    *out=f;return 1;
}

/* Force and moment constraints in the orthonormal u,v basis. */
INLINE void configure(LoadBT *g,P2 D){
    P2 r0=g->e[0].p,r1=g->e[1].p,r2=g->e[2].p;
    P2 a=sub2(r0,r1);R scale=1./len2(a);
    g->u=mul2(a,scale);g->v=rot2(g->u);
    g->b[0].z=-scale*det2(r1,D);
    g->b[0].a=mul2(rot2(sub2(r1,r2)),scale);
    g->b[1].z=prod(g->v,D)-g->b[0].z;
    g->b[1].a=mul2(inc2(g->v,g->b[0].a),-1.);
    g->a.z=prod(g->u,D);
    g->a.a=mul2(g->u,-1.);
}
INLINE int jaw_cut(const LoadBT *g,P2 h,P3 *forces,Line2 *cut){
    Ends z[2];R b[2];
    for(int i=0;i<2;++i){
        Fric e=g->e[i];b[i]=value(g->b[i],h);
        int s=b[i]>=0.?1:-1;
        R top=support(e,mul2(g->v,s),g->mu);
        if(s*b[i]>top){
            *cut=plane(mul2(g->b[i].a,s),top-s*g->b[i].z);return 0;
        }
        z[i]=section(e,g->u,g->v,b[i],g->mu);
    }
    R t=value(g->a,h);
    int s=(t>z[0].hi+z[1].hi)?1:((t<z[0].lo+z[1].lo)?-1:0);
    if(s){
        Line2 w=plane(mul2(g->a.a,s),-s*g->a.z);
        for(int i=0;i<2;++i){
            R slope=bound(s>0?z[i].gp:z[i].gm,-1.e12,1.e12);
            P2 a=sub2(mul2(g->u,s),mul2(g->v,slope));
            w.a=sub2(w.a,mul2(g->b[i].a,slope));
            w.b+=support(g->e[i],a,g->mu)+slope*g->b[i].z;
        }
        *cut=w;
        return 0;
    }
    R x=.5*(high(z[0].lo,t-z[1].hi)+low(z[0].hi,t-z[1].lo));
    for(int i=0;i<2;++i){
        P2 y=inc2(mul2(g->u,i?t-x:x),mul2(g->v,b[i]));
        if(!lift_tooth(y,g->e[i],g->mu,forces+i))return -1;
    }
    return 1;
}
INLINE int confirm(const LoadBT *g,P2 D,const P3 *f){
    P2 total=xv(0.,0.);R moment=0.;
    for(int i=0;i<3;++i){
        total=inc2(total,xz(f[i]));
        moment+=det2(g->e[i].p,xz(f[i]));
        if(!valid3(f[i],g->e[i],g->mu))return 0;
        if(!(ABS(pr3(g->joint[i].a,f[2]))<=g->joint[i].b+1.e-10))return 0;
    }
    return len2(sub2(total,D))<5.e-10 && ABS(moment)<5.e-10;
}
INLINE int contradiction(Line2 a,Line2 b,Line2 c,R radius){
    /* Any nonnegative combination with a negative bound, including the
     * remaining possible contribution within the bounding ball, suffices. */
    R u=det2(b.a,c.a),v=det2(c.a,a.a),w=det2(a.a,b.a);
    if(u<0. || (u==0. && (v<0. || (v==0. && w<0.)))){u=-u;v=-v;w=-w;}
    if(v<0.||w<0.||u+v+w<1.e-14)return 0;
    P2 q=inc2(mul2(a.a,u),inc2(mul2(b.a,v),mul2(c.a,w)));
    return a.b*u+b.b*v+c.b*w+radius*len2(q)<-2.e-10*(u+v+w);
}
BT_NI int explore(LoadBT *g,P2 D,int arms,P3 *f,int *iterations){
    configure(g,D);
    P2 h=xv(0.,0.);
    f[2]=xyv(0.,0.,0.);
    *iterations=0;
    Line2 test;
    int u=jaw_cut(g,h,f,&test);
    if(u==1)return confirm(g,D,f)?1:-1;
    if(u<0 || !(test.b<-1.e-10*(1.+len2(test.a))))return -1;
    if(!arms)return 0;
    R radius=g->e[2].c*SQ(1.+sq(g->mu));
    if(radius*len2(test.a)+test.b < -1.e-9)return 0;
    Line2 cuts[BT_N+5];
    P2 v[BT_N+6];
    for(int i=0;i<4;++i){
        P2 a=xv((i==0?1.:(i==2?-1.:0.)),(i==1?1.:(i==3?-1.:0.)));
        cuts[i]=plane(a,radius);
        v[i]=mul2(inc2(a,rot2(a)),radius);
    }
    int m=4;
    for(int tick=0;tick<BT_N;++tick){
        *iterations=tick+1;
        R c=len2(test.a);
        if(!(c>1.e-16))return test.b+radius*c < -1.e-9 ? 0:-1;
        Line2 y=plane(mul2(test.a,1./c),test.b/c);
        if(y.b+radius < -2.e-10)return 0;
        if(!(prod(y.a,h)-y.b>1.e-12))return -1;
        int first=-1,last=-1,count=0;P2 a=xv(0.,0.),b=xv(0.,0.);
        int start=0;
        for(int i=0;i<m;++i){
            R d=prod(v[i],y.a)-y.b;
            if(d<=0.){start=i;count++;}
        }
        if(!count){
            for(int j=0;j<tick+4;++j)for(int k=0;k<j;++k)
                if(contradiction(cuts[k],cuts[j],y,radius))return 0;
            return -1;
        }
        if(count>=m)return -1;
        /* Rotate the polygon into the order A, outside..., B, inside...
         * Then replace the omitted run in place with two intersections. */
        for(int i=0;i<m;++i){
            int j=i+1==m?0:i+1;
            R x=prod(v[i],y.a)-y.b,z=prod(v[j],y.a)-y.b;
            if((x<=0.)==(z<=0.))continue;
            P2 p=inc2(v[i],mul2(sub2(v[j],v[i]),x/(x-z)));
            if(x<=0.){a=p;first=i;}else{b=p;last=j;}
        }
        if(first<0||last<0)return -1;
        int gap=m-count;
        if(first<last){
            if(gap==1){
                for(int j=m-1;j>=last;--j)v[j+1]=v[j];
            }else{
                for(int j=last;j<m;++j)v[j-gap+2]=v[j];
            }
            v[first+1]=a;v[first+2]=b;
        }else{
            for(int j=0;j<count;++j)v[j]=v[last+j];
            v[count]=a;v[count+1]=b;
        }
        m=count+2;
        h=xv(0.,0.);
        for(int j=0;j<m;++j)h=inc2(h,v[j]);
        h=mul2(h,1./m);
        cuts[4+tick]=y;
        if(!hand_cut(g,h,f+2,&test))continue;
        u=jaw_cut(g,h,f,&test);
        if(u<0)return -1;
        if(u>0)return confirm(g,D,f)?1:-1;
    }
    return -1;
}

/* -1 unresolved, 0 verified exclusion, 1 verified capacity above the buffer.
 * Only a failure at the lower load is used as a negative result. */
BT_NI int buffered(LoadBT *g,P2 D,int arms,P3 *f,int *count){
    int a=0,b=0;
    int u=explore(g,mul2(D,1.000002),arms,f,&a);
    if(u==1){*count=a;return 1;}
    int v=explore(g,mul2(D,.999998),arms,f,&b);
    *count=a+b;
    if(v==0)return 0;
    return -1;
}
INLINE LoadBT decode_bt(const R *x,R mu){
    LoadBT g;
    for(int i=0;i<3;++i){
        const R *q=x+3*i;
        g.e[i].p=xv(q[0],q[2]);
        g.e[i].n=xyv(q[9],q[10],q[11]);
        g.e[i].c=x[18+(i==2)]/x[20];
        g.joint[i].a=xyv(q[21],q[22],q[23]);
        g.joint[i].b=2.*x[30+i];
    }
    g.mu=mu;
    return g;
}
ENTRY void testprojection(const R *x,const R *d,R *out,int n){
    LOOP(n){
        LoadBT g=decode_bt(x+33*i,d[2]);
        P2 D=xv(-d[0],-d[1]);
        P3 f[3];int t;
        R *p=out+13*i;
        p[0]=buffered(&g,D,0,f,&t);
        p[1]=t;
        p[2]=buffered(&g,D,1,f,&t);
        p[3]=t;
        for(int j=0;j<3;++j){
            p[4+3*j]=p[2]==1?f[j].x:0.;
            p[5+3*j]=p[2]==1?f[j].y:0.;
            p[6+3*j]=p[2]==1?f[j].z:0.;
        }
    }
}