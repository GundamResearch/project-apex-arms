/* CO2. Distance between closed triangles. For disjoint triangles in 3D,
   either a vertex projects onto its nearest opposite triangle, or
   two edges have interior closest points. Also test for crossing. */
INLINE R interval_gap(R a,R b,R c,R d){return high(0.,high(c-b,a-d));}
INLINE R box_gap(Point s,Point t,const R *b){
    return sq(interval_gap(s.x,t.x,b[0],b[3]))+sq(interval_gap(s.y,t.y,b[1],b[4]))+sq(interval_gap(s.z,t.z,b[2],b[5]));
}
INLINE R skew(Point a,Point u,Point b,Point v,R best){
    Point n=cross_vec(u,v),d=sub(b,a);
    R den=ip2(n);
    if(den<=1.e-51)return best;
    R z=inner(n,d);
    if(z*z>=den*best)return best;
    R s=inner(cross_vec(d,v),n);
    if(s<=0.||s>=den)return best;
    R t=inner(cross_vec(d,u),n);
    if(t<=0.||t>=den)return best;
    return (z*z)/den;
}
INLINE R pairgap(Point v[3],Point w[3],R best){
    if(triangles_hit(v[0],v[1],v[2],w[0],w[1],w[2]))return 0.;
    for(int i=0;i<3;++i){
        best=low(best,face2(sub(v[0],w[i]),sub(v[1],w[i]),sub(v[2],w[i])));
        best=low(best,face2(sub(w[0],v[i]),sub(w[1],v[i]),sub(w[2],v[i])));
    }
    for(int i=0;i<3;++i){
        Point u=sub(v[(i+1)%3],v[i]);
        for(int k=0;k<3;++k){
            best=skew(v[i],u,w[k],sub(w[(k+1)%3],w[k]),best);
        }
    }
    return best;
}
ENTRY void bvh_gap(const R *source,const R *target,const R *bvh,const R *frame,const R *ceil,R *out,int nt,int m,int N){
    LOOP(N){
        int pose=i/nt;
        const R *a=source+(i-pose*nt)*9,*b=frame+12*pose;
        Point v[3]={coord(b,a),coord(b,a+3),coord(b,a+6)};
        Point s={min3(v[0].x,v[1].x,v[2].x)-1.e-12,min3(v[0].y,v[1].y,v[2].y)-1.e-12,min3(v[0].z,v[1].z,v[2].z)-1.e-12};
        Point t={max3(v[0].x,v[1].x,v[2].x)+1.e-12,max3(v[0].y,v[1].y,v[2].y)+1.e-12,max3(v[0].z,v[1].z,v[2].z)+1.e-12};
        R best=sq(ceil[pose]);int hit=-1;
        int walk[32],n=1;walk[0]=1;
        while(n&&best>0.){
            int j=walk[--n];
            if(box_gap(s,t,bvh+6*j)>best)continue;
            if(j<m){
                R x=box_gap(s,t,bvh+12*j),y=box_gap(s,t,bvh+12*j+6);
                if(y<x){if(x<=best)walk[n++]=2*j;if(y<=best)walk[n++]=2*j+1;}
                else{if(y<=best)walk[n++]=2*j+1;if(x<=best)walk[n++]=2*j;}
            }else{
                const R *q=target+9*(j-m);
                Point w[3]={vector3(q),vector3(q+3),vector3(q+6)};
                R next=pairgap(v,w,best);
                if(next<best){best=next;hit=j-m;}
            }
        }
        out[2*i]=SQ(best);out[2*i+1]=hit;
    }
}
