/* CS3. Growth beyond simple body scale. Force-response maps only. */
INLINE R transverse(R b,int regime){
 if(regime==1)return b*b;
 if(regime==2)return 1.;
 if(regime==3)return b;
 if(regime==6)return cb(b);
 R v=b*b-1.,u=0.;
 for(int j=0;j<8;++j){
    R h=residual2[j];if(regime==4)h=.5*(1.+h);
    u+=fractional[j]/(1.+v*h);
 }
 return cb(b)*u;
}
INLINE R change(R b,const R *p){
 return p[C_NICHE]*transverse(b,(int)p[C_DOSE])/sq(b);
}
INLINE R contact_cost(int tooth,int j,R v){
 return lerp(load_curve[tooth][j],load_curve[tooth][j+1],v);
}
INLINE R penetration(Body b,R depth,const R *p,U word,R ratio){
 if(p[C_BRIDGE]==1.)return pressure(b,depth)*ratio;
 R d=bound((depth/(b.s*b.cl)-1.)/6.,0.,6.);
 int j=mini(5,(int)FLOOR(d));
 int group=(int)(word>>30);
 int first=3*(group>>1)+(group&1);
 int k=first+(int)((word>>29)&1u);
 R u=contact_cost(k,j,d-j);
 if(p[C_BRIDGE]==3.)u+=contact_cost(2*first+1-k,j,d-j);
 return sq(b.b/b.th)*ratio/u;
}
ENTRY void cranial_test(const R *in,R *out,int n){
 LOOP(n){
    const R *v=in+10*i;R *z=out+i*3;
    Body b;
    b.b=v[0];b.th=v[1];b.s=v[2];b.cl=v[3];
    R a[NP];
    a[C_DOSE]=v[5];a[C_NICHE]=v[6];a[C_BRIDGE]=v[7];
    U word=((U)v[8]<<30)|((U)v[9]<<29);
    R t=change(b.b,a);
    z[0]=transverse(b.b,(int)v[5]);
    z[1]=penetration(b,v[4],a,word,t);
    z[2]=BITE0*sq(b.s*b.b)*t;
 }
}