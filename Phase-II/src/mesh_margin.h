/* BV4A. Distance to a triangle after mapping a centred ellipsoid to a sphere. */
typedef struct {R x,y,z;} Point;
INLINE Point coord(const R *h,const R *p){
   Point v={h[0]*p[0]+h[1]*p[1]+h[2]*p[2]+h[3],
            h[4]*p[0]+h[5]*p[1]+h[6]*p[2]+h[7],
            h[8]*p[0]+h[9]*p[1]+h[10]*p[2]+h[11]};
   return v;
}
INLINE R inner(Point a,Point b){return a.x*b.x+a.y*b.y+a.z*b.z;}
INLINE Point sub(Point a,Point b){Point v={a.x-b.x,a.y-b.y,a.z-b.z};return v;}
INLINE R ip2(Point a){return inner(a,a);}
INLINE Point cross_vec(Point a,Point b){
    Point w={a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};return w;
}
INLINE R segment2(Point a,Point b){
    Point d=sub(b,a);
    R t=bound(-inner(a,d)/ip2(d),0.,1.);
    return sq(a.x+t*d.x)+sq(a.y+t*d.y)+sq(a.z+t*d.z);
}
INLINE R face2(Point a,Point b,Point c){
    Point n=cross_vec(sub(b,a),sub(c,a));
    if(inner(cross_vec(a,b),n)>=0. && inner(cross_vec(b,c),n)>=0. && inner(cross_vec(c,a),n)>=0.){
        R d=inner(n,a);
        return d*d/ip2(n);
    }
    return low(low(segment2(a,b),segment2(a,c)),segment2(b,c));
}
ENTRY void margins(const R *frame,const R *points,const int *edges,R *out,int n){
#ifdef __CUDACC__
    int i=blockIdx.x;
    if(i>=n)return;
    int lane=threadIdx.x,steps=blockDim.x;
    __shared__ R best[128],verts[128];
    __shared__ int arg[128];
#else
  for(int i=0;i<n;++i){
    int lane=0,steps=1;
#endif
    const R *P=frame+36*i;
    R d=1.e20,y=1.e20;int index=-1;
    for(int j=lane;j<NTRI;j+=steps){
       const int *f=edges+j*4;
       const R *m=P+12*f[0];
       Point a=coord(m,points+3*f[1]),b=coord(m,points+3*f[2]),c=coord(m,points+3*f[3]);
       R k=face2(a,b,c);
       y=low(y,low(ip2(a),low(ip2(b),ip2(c))));
       if(k<d){d=k;index=j;}
    }
#ifdef __CUDACC__
    best[lane]=d;verts[lane]=y;arg[lane]=index;
    __syncthreads();
    for(int h=64;h>0;h/=2){
        if(lane<h){
            int k=lane+h;
            if(best[k]<best[lane]||(best[k]==best[lane]&&arg[k]<arg[lane])){
                best[lane]=best[k];arg[lane]=arg[k];
            }
            verts[lane]=low(verts[lane],verts[k]);
        }
        __syncthreads();
    }
    if(lane)return;
    d=best[0];index=arg[0];y=verts[0];
#endif
    out[3*i]=SQ(d);out[3*i+1]=SQ(y);out[3*i+2]=index;
#ifndef __CUDACC__
  }
#endif
}
