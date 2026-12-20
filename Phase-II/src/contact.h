/* BA to BE. Coordinates after removing total linear scale. */
INLINE int brack(R v,int size){return mini(size-2,maxi(0,(int)FLOOR(v)));}
INLINE R inside(R t,R lo0,R hi0,R fallback){
 return (t<lo0 || t>hi0)?fallback:t;
}
INLINE R contact(const int * RESTRICT rows,const US * RESTRICT val,R L,R J,R z,R b,R x){
 if(L<.5||L>2.5||J<.4||J>2.||z<-.40||z>1.60||b<.04||b>1.48||x<0.||x>2.16)return 0;
 R l=20.*(L-.5),a=20.*(J-.4);
 int il=brack(l,41),ia=brack(a,33);
 l-=il;a-=ia;
 R ans=0;
 for(int h=0;h<2;++h){
    int i=il+h;
    R m=(.5+.05*i)/L;
    R c=50.*(inside(z*m,-.4,1.60,z)+.40);
    R y=50.*(inside((b-.400676)*m+.400676,.04,1.48,b)-.04);
    R v=50.*inside(x*m,0.,2.16,x);
    int k=brack(c,101),j=brack(y,73),ix=brack(v,109);
    c-=k;y-=j;v-=ix;
    R pack=0;
    for(int p=0;p<8;++p){
        int r1=(p&1),r2=((p>>1)&1),r3=(p>>2);
        int off=3*((((i*33+ia+r1)*101)+k+r2)*73+j+r3);
        int start=rows[off+1],stop=rows[off+2];
        if(ix+1<start||ix>=stop)continue;
        int ad=rows[off]+ix;
        R p0=(ix>=start)?val[ad]:0;
        R p1=(ix+1<stop)?val[ad+1]:0;
        pack+=(r1?a:(1.-a))*(r2?c:(1.-c))*(r3?y:(1.-y))*lerp(p0,p1,v);
    }
    ans+=(h?l:(1.-l))*pack;
 }
 return clip(ans/65535.);
}
/* Pair-weighted load scale. The Jacobian already includes arm length.
 * Min of hook retention, area and a section-limited moment ratio. */
INLINE R pull(Body b,R score){
 R limit=low(b.am,low(b.ag*SQ(b.am),POW(b.bone,1.5)));
 return 1300.*sq(b.s)*score*limit;
}
INLINE R footprint(R t){
 // median footprint at 1 to 37 mm. Only for queries within the empirical range.
 R d=bound((t-1.)/6.,0.,6.);
 int k=brack(d,7);
 R l,r0;
 switch(k){
 case 0:l=11.8260;r0=75.8430;break;
 case 1:l=75.8430;r0=114.7950;break;
 case 2:l=114.7950;r0=179.2995;break;
 case 3:l=179.2995;r0=225.6090;break;
 case 4:l=225.6090;r0=275.9025;break;
 default:l=275.9025;r0=322.4740;break;
 }
 return lerp(l,r0,d-k);
}
INLINE R pressure(Body b,R depth){
 return 16023.312957*sq(b.b/b.th)/footprint(depth/(b.s*b.cl));
}