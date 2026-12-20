/* CO. First forward hit along a rest-frame face normal, 64 bit, no backface culling.
   The target is a full original bone, sorted into the same BVH used by BV4C.
   No target surface is selected on the basis of the hits. */
INLINE Point vertex3(const R *p){Point v={p[0],p[1],p[2]};return v;}
INLINE int slab(R s,R d,R a,R b,R *l,R *h){
    if(a>b)return 0;
    a-=1.e-12;b+=1.e-12;
    if(ABS(d)<1.e-19)return (a<=s&&s<=b);
    R x=(a-s)/d,y=(b-s)/d;
    *l=high(*l,low(x,y));*h=low(*h,high(x,y));
    return *h>=*l;
}
INLINE int bb_hit(Point p,Point d,const R *box,R current){
    R l=0.,h=current;
    return slab(p.x,d.x,box[0],box[3],&l,&h)
      &&slab(p.y,d.y,box[1],box[4],&l,&h)
      &&slab(p.z,d.z,box[2],box[5],&l,&h);
}
INLINE int cast_at(Point p,Point d,const R *bvh,const R *target,int m,R *t){
    int walk[32],n=1,hit=-1;walk[0]=1;
    while(n){
        int j=walk[--n];
        if(!bb_hit(p,d,bvh+6*j,t[0]))continue;
        if(j<m){
            walk[n++]=j*2+1;walk[n++]=j*2;
        }else{
            j-=m;
            Point a=vertex3(target+9*j);
            Point e=sub(vertex3(target+9*j+3),a),f=sub(vertex3(target+9*j+6),a);
            Point h=cross_vec(d,f),u=sub(p,a),q=cross_vec(u,e);
            R det=inner(e,h);
            if(ABS(det)<1.e-23)continue;
            R s=inner(u,h)/det,v=inner(d,q)/det;
            if(s<0.||v<0.||v+s>1.)continue;
            R w=inner(f,q)/det;
            if(w<=0.||w>=t[0])continue;
            hit=j;t[0]=w;t[1]=s;t[2]=v;
        }
    }
    return hit;
}
ENTRY void contact_rays(const R *start,const R *target,const R *bvh,const R *frame,R *out,int nt,int m,int N){
    LOOP(N){
        int pose=i/nt;
        const R *a=start+(i-pose*nt)*6,*b=frame+12*pose;
        Point p=coord(b,a);
        Point d={b[0]*a[3]+b[1]*a[4]+b[2]*a[5],
                 b[4]*a[3]+b[5]*a[4]+b[6]*a[5],
                 b[8]*a[3]+b[9]*a[4]+b[10]*a[5]};
        R t[3]={1.e3,0.,0.};
        int j=cast_at(p,d,bvh,target,m,t);
        out[4*i]=j;out[4*i+1]=t[0];out[4*i+2]=t[1];out[4*i+3]=t[2];
    }
}
