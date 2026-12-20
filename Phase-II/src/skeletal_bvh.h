/* BV4C. Rigid triangle intersection in a static BVH. Header imports mesh_margin.h.
   Use axes on both face normals, edge cross products and in-plane edge normals.
   Contacts within eps of tangency count as an intersection. */
INLINE Point vector3(const R *p){Point v={p[0],p[1],p[2]};return v;}
INLINE R min3(R a,R b,R c){return low(a,low(b,c));}
INLINE R max3(R a,R b,R c){return high(a,high(b,c));}
INLINE int separates(Point dir,Point a,Point b,Point c,Point u,Point v,Point w){
    R x=inner(dir,a),y=inner(dir,b),z=inner(dir,c);
    R h=inner(dir,u),k=inner(dir,v),m=inner(dir,w);
    R delta=1.e-11*SQ(ip2(dir));
    return (min3(x,y,z)>max3(h,k,m)+delta)||(min3(h,k,m)>max3(x,y,z)+delta);
}
INLINE int triangles_hit(Point a,Point b,Point c,Point u,Point v,Point w){
    Point m[3]={sub(b,a),sub(c,b),sub(a,c)},n[3]={sub(v,u),sub(w,v),sub(u,w)};
    Point norm=cross_vec(m[0],m[1]),other=cross_vec(n[0],n[1]);
    if(separates(norm,a,b,c,u,v,w)||separates(other,a,b,c,u,v,w))return 0;
    for(int j=0;j<3;++j){
        for(int k=0;k<3;++k){
            if(separates(cross_vec(m[j],n[k]),a,b,c,u,v,w))return 0;
        }
    }
    for(int j=0;j<3;++j){
        if(separates(cross_vec(norm,m[j]),a,b,c,u,v,w)||
            separates(cross_vec(other,n[j]),a,b,c,u,v,w))return 0;
    }
    return 1;
}
INLINE int box_intersect(Point s,Point t,const R *b){
    return (b[0]<=t.x&&b[1]<=t.y&&b[2]<=t.z&&b[3]>=s.x&&b[4]>=s.y&&b[5]>=s.z);
}
/* Pair of hits per report: number and index of last intersected triangle. */
ENTRY void skeletal(const R *v1,const R *v2,const R *bvh,const R *frame,int *n_pair,int nt,int depth,int N){
 LOOP(N){
    int p=i/nt;const R *m=frame+p*12;
    const R *v=v1+(i-p*nt)*9;
    Point a=coord(m,v),b=coord(m,v+3),c=coord(m,v+6);
    Point s={min3(a.x,b.x,c.x)-1.e-11,min3(a.y,b.y,c.y)-1.e-11,min3(a.z,b.z,c.z)-1.e-11};
    Point t={max3(a.x,b.x,c.x)+1.e-11,max3(a.y,b.y,c.y)+1.e-11,max3(a.z,b.z,c.z)+1.e-11};
    int stack[32];int k=0;int n=0,last=-1;
    stack[k++]=1;
    while(k){
        int j=stack[--k];
        if(!box_intersect(s,t,bvh+6*j))continue;
        if(j<depth){
            stack[k++]=2*j;stack[k++]=2*j+1;
        }else{
            const R *w=v2+9*(j-depth);
            if(triangles_hit(a,b,c,vector3(w),vector3(w+3),vector3(w+6))){++n;last=j-depth;}
        }
    }
    n_pair[2*i]=n;n_pair[2*i+1]=last;
 }
}
ENTRY void object_test(const R *ax,const R *bvh,const R *locations,R *answer,int depth,int N){
 LOOP(N){
   const R *input=locations+6*i;
   R r=input[5];
   Point offset={input[0],0.,input[1]};
   R ax0=input[2],az0=input[3];
   int stack[32];int k=0;R best=sq(r+input[4]);
   int last=-1;
   stack[k++]=1;
   while(k){
     int j=stack[--k];
     const R *b=bvh+6*j;
     R bound2=sq((bound(offset.x,b[0],b[3])-offset.x)*ax0)+sq(bound(0.,b[1],b[4]))+sq((bound(offset.z,b[2],b[5])-offset.z)*az0);
     if(bound2>best)continue;
     if(j<depth){
       stack[k++]=2*j;stack[k++]=2*j+1;
     }else{
       const R *w=ax+9*(j-depth);
       Point tri[3];
       for(int s=0;s<3;++s){
          Point t=sub(vector3(w+3*s),offset);
          t.x*=ax0;t.z*=az0;tri[s]=t;
       }
       R dist=face2(tri[0],tri[1],tri[2]);
       if(dist<best){best=dist;last=j-depth;}
     }
   }
   answer[2*i]=SQ(best)-r;answer[2*i+1]=last;
 }
}
ENTRY void plain_test(const R *a,const R *b,int *out,int n){
 LOOP(n){
   const R *v=a+9*i,*w=b+9*i;
   out[i]=triangles_hit(vector3(v),vector3(v+3),vector3(v+6),vector3(w),vector3(w+3),vector3(w+6));
 }
}