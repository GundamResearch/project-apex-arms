/* BF. The table is indexed by length, drop, half-width, x and excursion.
 * Each x-z vertex supplies an actual separating plane. At query time use
 * the maximum of four such affine bounds. A convex interpolation of their
 * values alone is unsafe near gaps between facets. */
INLINE R coverage(const R *plane, int off,R x,R h){
 const R *v=plane+3*off;return v[0]*x+v[1]*h+v[2];
}
INLINE R buy(const US *RESTRICT vals,const R *RESTRICT plane,R L,R J,R z,R b,R x,int rule){
 if(L<.5||L>2.5||J<.4||J>2.||z<-.75||z>2.75||b<.12||b>2.||x<-.25||x>4.75)return 0.;
 R a=(L-.5)*20.,p=(J-.4)*10.,f=(z+.75)*16.,d=(b-.12)*25.,w=(x+.25)*16.;
 int i=brack(a,41),j=brack(p,17),h=brack(f,57),k=brack(d,48),m=brack(w,81);
 int cell=h*81+m;
 R safe=high(high(coverage(plane,cell,x,z),coverage(plane,cell+1,x,z)),high(coverage(plane,cell+81,x,z),coverage(plane,cell+82,x,z)));
 if(b>safe)return 0.;
 a-=i;p-=j;f-=h;d-=k;w-=m;
 R s=0.;
 for(int op=0;op<8;++op){
   int b0=op&1,b1=(op>>1)&1,b2=op>>2;
   int ix=((((i+b0)*57+h+b1)*48+k+b2)*81+m)*17+j;
   R v0=lerp(vals[ix],vals[ix+1],p);
   R v1=lerp(vals[ix+17],vals[ix+18],p);
   s+=(b0?a:1.-a)*(b1?f:1.-f)*(b2?d:1.-d)*lerp(v0,v1,w);
 }
 s=clip(s/65535.);
 return rule==1?pos((s-.25)/.75):s;
}