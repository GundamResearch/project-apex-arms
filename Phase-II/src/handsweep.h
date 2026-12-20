/* BW2. Trace the exposed projected hull under all normals (0,1,t).
   Use the terminal point with larger z for an exact tie. */
INLINE R at_y(const R *r0,const R *p){return r0[3]*p[0]+r0[4]*p[1]+r0[5]*p[2];}
INLINE R at_z(const R *r0,const R *p){return r0[6]*p[0]+r0[7]*p[1]+r0[8]*p[2];}
ENTRY void sweep_support(const R *vec,const R *hand,int *who,R *cut,R *failure,int stride,int n){
 LOOP(n){
    const R *rot=vec+24*i+6;
    int m=-1;R best=-1.e10,ys=0.,zs=0.;
    for(int k=0;k<NV;++k){
        const R *p=hand+4*k;
        R y=at_y(rot,p),z=at_z(rot,p);
        R s=y-TLIM*z;
        if(s>best||(s==best&&z>zs)){best=s;m=k;ys=y;zs=z;}
    }
    R lower=-TLIM;
    R flaw=0.;
    int count=0;
    for(;count<BOOK;++count){
        int m2=-1;R top=TLIM,yo=0.,zo=0.;
        for(int k=0;k<NV;++k){
            const R *p=hand+4*k;
            R y=at_y(rot,p),z=at_z(rot,p);
            R d=z-zs;
            if(d>0.&&ys-y<=d*top){
                R test=(ys-y)/d;
                if(test<top||(test==top&&z>zo)){
                    m2=k;top=test;yo=y;zo=z;
                }
            }
        }
        flaw=high(flaw,lower-top);
        who[i+(count+1)*stride]=m;cut[i+count*stride]=lower;
        if(m2<0||top>=TLIM)break;
        m=m2;ys=yo;zs=zo;lower=top;
    }
    who[i]=count+1;failure[i]=flaw;
 }
}