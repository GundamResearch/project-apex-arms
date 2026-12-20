/* BF5. Lower-bound contact. A grid corner may nominate a pose, never its force. */
typedef struct {R x,y,z;} XYZ;
typedef struct {
  const int *grids;    // 154466352 indices per configuration, one based
  const R *planes;     // 57 x 81 support witnesses of the bony thorax
  const R *positions;  // 269001 x 12 in homologous coordinates
  R ox,ax,az,ratio;
} Shape;
INLINE R product(XYZ a,XYZ b){return a.x*b.x+a.y*b.y+a.z*b.z;}
INLINE XYZ subtract(XYZ a,XYZ b){
 XYZ ans={a.x-b.x,a.y-b.y,a.z-b.z};return ans;
}
INLINE XYZ scale_xyz(XYZ a, R ax,R az){
 XYZ ans={a.x*ax,a.y,a.z*az};return ans;
}
INLINE int crosses(XYZ a,XYZ b,R l,R end){
 XYZ u=subtract(b,a);
 R t=bound(-product(a,u)/product(u,u),0.,end);
 XYZ q={a.x+t*u.x,a.y+t*u.y,a.z+t*u.z};
 return product(q,q)<sq(l);
}
INLINE R probe(const R *p,Shape g,XYZ O,R l,R arc,R x,R b,R z,R root,R tol){
 if(p[10]>arc||p[11]==0)return 0.;
 XYZ tip={p[6]*l-x,g.ox+p[7]*l,p[8]*l-z};
 XYZ v=scale_xyz(tip,g.ax,g.az);
 R rr=product(v,v),eps=tol*g.ratio;
 if(rr<=0||rr>sq(b+eps)||rr<sq(pos(b-eps)))return 0.;
 XYZ nrm=scale_xyz(v,g.ax,g.az);
 R nn=product(nrm,nrm);
 if(sq(v.y)<.16*nn)return 0.;
 R weight=1.-sq((1.-b/SQ(rr))/tol)*product(tip,tip);
 if(weight<=0.)return 0.;
 XYZ wr={p[3]*l-x,g.ox+p[4]*l,p[5]*l-z};
 XYZ end=subtract(tip,wr);
 R c=product(nrm,end);
 if(c>0&&c*c>.04*nn*product(end,end))return 0.;
 XYZ K=scale_xyz(wr,g.ax,g.az);
 if(crosses(K,v,b+.044*root,.55))return 0.;
 XYZ elbow={p[0]*l-x,g.ox+p[1]*l,p[2]*l-z};
 XYZ J=scale_xyz(elbow,g.ax,g.az);
 if(crosses(J,K,b+.047*root,1.)||crosses(O,J,b+.062*root,1.))return 0.;
 return p[9]*sq(weight);
}
INLINE R grip_site(Shape g,R L,R J,R z,R b,R x,int *chosen){
 *chosen=-1;
 if(L<.5||L>2.5||J<.4||J>2.||z<-.75||z>2.75||b<.12||b>2.||x<-.25||x>4.75)return 0.;
 int i=brack((L-.5)*20.,41),j=brack((J-.4)*10.,17),h=brack((z+.75)*16.,57),k=brack((b-.12)*25.,48),m=brack((x+.25)*16.,81);
 int cell=h*81+m;
 const R *u=g.planes;
 R safe=high(high(coverage(u,cell,x,z),coverage(u,cell+1,x,z)),high(coverage(u,cell+81,x,z),coverage(u,cell+82,x,z)));
 if(b>safe-2.e-6)return 0.;
 R root=SQ(L)*g.ratio;
 XYZ O={-x*g.ax,g.ox,-z*g.az};
 if(product(O,O)<sq(b+.062*root))return 0.;
 R t=0.,tol=low(.085,.045+.025*b);
 int last=-1;
 for(int op=0;op<16;++op){
    int pt=((((i+(op&1))*57+h+((op>>1)&1))*48+k+((op>>2)&1))*81+m+(op>>3))*17+j;
    for(int rr=0;rr<2;++rr){
        int l=g.grids[pt+rr]-1;
        if(l>=0&&l!=last){
           R score=probe(g.positions+l*12,g,O,L,J,x,b,z,root,tol);
           if(score>t){t=score;*chosen=l;}
           last=l;
        }
    }
 }
 return t;
}
INLINE Shape build_shape(const int *grid,const R *plane,const R *arm,const R *config){
 Shape v={grid,plane,arm,config[0],config[1],config[2],config[3]};return v;
}