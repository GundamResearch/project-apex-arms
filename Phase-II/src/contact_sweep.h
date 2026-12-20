/* BT3. Rebuild actual contact positions and guard the full placement in
 * dimensionless reference geometry. The last force channels use SI units. */
typedef struct { P2 left,right; int alive; } Circle;
INLINE int restrict_arc(Circle *f,P2 w,R gap){
    R d=prod(w,w);
    if(d<=gap*gap)return 0;
    int a=0,b=0;
    if(f->alive){
        a=prod(f->left,w)>gap;
        b=prod(f->right,w)>gap;
        if(a&&b)return 1;
    }
    P2 r0=mul2(w,gap/d);
    P2 q=mul2(rot2(w),SQ(d-gap*gap)/d);
    P2 low0=sub2(r0,q),high0=inc2(r0,q);
    if(f->alive&&!a&&!b){
        if(!(det2(f->left,low0)>=0. && det2(low0,f->right)>=0.))return 0;
    }
    if(!a)f->left=low0;
    if(!b)f->right=high0;
    f->alive=1;
    return det2(f->left,f->right)>0.;
}
INLINE int add_vertex(Circle *f,P2 v,const P3 *arm,R gap){
    for(int j=0;j<3;++j){
        if(!restrict_arc(f+j,sub2(v,xz(arm[j])),gap))return 0;
        if(!restrict_arc(f+j,sub2(v,xz(arm[j+1])),gap))return 0;
    }
    return 1;
}
INLINE P2 turn2(P2 p,P2 z){return xv(p.x*z.x-p.z*z.z,p.x*z.z+p.z*z.x);}
INLINE P2 both2(P2 a,P2 rot,R x,R z){return inc2(a,turn2(rot,xv(x,z)));}
INLINE P3 product3(P3 a,P3 b){
    return xyv(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
INLINE P3 minus3(P3 a,P3 b){return xyv(a.x-b.x,a.y-b.y,a.z-b.z);}
INLINE P3 direct3(const R *a){return xyv(a[0],a[1],a[2]);}
INLINE R ray_measure(P2 a,R y,const R *q){
    R measure=sq(a.x*q[7])+sq(a.z*q[8])+y*y;
    R gap=q[4]/SQ(measure)-1.;
    return pos(gap)*SQ(prod(a,a)+y*y);
}
INLINE R linkcheck(P2 u,P2 v,const R *q){
    P2 p=xv(u.x*q[7],u.z*q[8]);
    P2 w=sub2(xv(v.x*q[7],v.z*q[8]),p);
    R t=clip(-prod(p,w)/prod(w,w));
    return (len2(inc2(p,mul2(w,t)))-q[4])/high(1.,high(q[7],q[8]));
}
BT_NI int headspace(const P3 *arm,P2 a,P2 rot,P2 b,P2 start,P2 end,R rel,R margin,R h){
    Circle f[3]={0};
    for(int i=0;i<N_UPPER;++i){
        P2 m=both2(a,rot,upper_outline[i][0],h*upper_outline[i][1]);
        if(!add_vertex(f,m,arm,rel+margin))return 0;
    }
    for(int i=0;i<N_LOWER;++i){
        R x=lower_outline[i][0],z=lower_outline[i][1]*h;
        if(!add_vertex(f,both2(b,start,x,z),arm,rel+margin))return 0;
        if(!add_vertex(f,both2(b,end,x,z),arm,rel+margin))return 0;
    }
    return 1;
}
INLINE void contact_at(R *x,int k,P3 p,const R *q){
    /* normalize by transverse radius and reflect into positive lateral side */
    P3 r0=xyv(p.x,ABS(p.y),p.z);
    P3 n=xyv(-r0.x*sq(q[7]),-r0.y,-r0.z*sq(q[8]));
    R c=1./SQ(pr3(n,n));
    R *v=x+3*k;
    v[0]=r0.x/q[4];v[1]=r0.y/q[4];v[2]=r0.z/q[4];
    v[9]=n.x*c;v[10]=n.y*c;v[11]=n.z*c;
}
/* q = geometry[0..9], mode, address, pose, linear, length, budget factor,
 * jaw N, hand N, challenge N, selected lower-jaw guard[10]. */
BT_NI int rebuild(const R *q,const R *pose,const R *cloud,R *x,R *audit){
    const R *z=q+19,*bones=pose+(int)q[12]*18;
    R h=q[6],s=q[13],arm=q[14],reach=.062*SQ(arm);
    P2 atlas=xv(z[8],z[9]),rot=xv(z[6],z[7]);
    P2 pin=both2(atlas,rot,PIN_X,PIN_Y*h);
    P2 end=turn2(rot,xv(cos(z[5]),sin(z[5])));
    P2 start=turn2(rot,xv(gapes[0][0],gapes[0][1]));
    int u=(int)z[1],l=(int)z[4],beta=(int)z[2]+21*((int)q[10]-1);
    P2 pa=both2(atlas,rot,dental[u][0],h*dental[u][1]);
    P2 pb=both2(pin,end,lower_tips[l][0],h*lower_tips[l][2]);
    contact_at(x,0,xyv(pa.x,h*upper_y[u],pa.z),q);
    contact_at(x,1,xyv(pb.x,h*lower_tips[l][1],pb.z),q);
    P3 A[4];A[0]=xyv(-q[2],ARM_Y,q[3]);
    R side=-ARM_Y;
    for(int j=1;j<4;++j){
        P3 d=mul3(direct3(bones+(j-1)*3),arm);
        A[j]=xyv(d.x+A[0].x,d.y+A[0].y,d.z+A[0].z);
        side=low(side,-A[j].y);
    }
    P3 f=A[3];
    f.y=-ABS(f.y);
    R k=q[4]/SQ(sq(f.x*q[7])+sq(f.y)+sq(f.z*q[8]));
    f=mul3(f,k);
    R correction=SQ(pr3(A[3],A[3]))*ABS(k-1.);
    contact_at(x,2,f,q);
    for(int j=0;j<3;++j){
        x[18+j]=q[16+j];
        P3 axis=direct3(bones+9+3*j);
        P3 v=product3(axis,mul3(minus3(f,A[j]),s));
        x[21+3*j]=v.x;x[22+3*j]=-v.y;x[23+3*j]=v.z;
        x[30+j]=(j==0?360.:(j==1?189.:54.))*q[15]*s*s*s*arm/q[18];
    }
    P2 root=xv(JAW_X-q[2],JAW_Y+q[3]);
    P2 v=sub2(atlas,root);
    P2 angle=turn2(mul2(v,1./len2(v)),xv(cervical[beta][0],-cervical[beta][1]));
    P2 B=inc2(root,mul2(angle,JAW_L1*q[5]));
    R cervical_gap=low(linkcheck(root,B,q),linkcheck(B,atlas,q));
    int clear=0;
    if(audit||cervical_gap>=.15){
        clear=1;
        for(int j=0;j<2;++j){
            Circle g[3]={0};
            if(!add_vertex(g,j?B:root,A,reach+.15)||!add_vertex(g,j?atlas:B,A,reach+.15)){clear=0;break;}
        }
    }
    R margin=high(1.,h)*RAW_RADIUS*sq(z[5]-FIRST_GAPE)/8.;
    side-=reach+.405*h;
    int spaced=0;
    if(audit||(clear&&side<=0.))spaced=headspace(A,atlas,rot,pin,start,end,reach,margin,h);
    int keep=cervical_gap>=.15 && clear && (spaced||side>0.);
    if(!audit&&!keep)return 0;
    R top=0.,lower=0.,pre=0.;
    for(int j=0;j<CLOUD_UP;++j){
        const R *m=cloud+3*j;
        top=high(top,ray_measure(both2(atlas,rot,m[0],h*m[2]),h*m[1],q));
        if(!audit&&top>.037)return 0;
    }
    for(int j=CLOUD_UP;j<CLOUD_END;++j){
        const R *m=cloud+3*j;
        R y=h*m[1];
        lower=high(lower,ray_measure(both2(pin,end,m[0],h*m[2]),y,q));
        pre=high(pre,ray_measure(both2(pin,start,m[0],h*m[2]),y,q));
        if(!audit&&(lower>.037||pre>=1.e-6))return 0;
    }
    if(audit){
        audit[0]=top;audit[1]=lower;audit[2]=pre;audit[3]=cervical_gap;
        audit[4]=clear;audit[5]=spaced;audit[6]=side;audit[7]=correction;
    }
    if(!(keep&&top<=.037&&lower<=.037&&pre<1.e-6))return 0;
    if(top>.015||lower>.015||correction>.035)return 1;
    return 2;
}
ENTRY void form_actual(const R *q,const R *pose,const R *cloud,R *out,int n){
    LOOP(n){
        R *p=out+i*42;
        p[41]=rebuild(q+i*29,pose,cloud,p,p+33);
    }
}
