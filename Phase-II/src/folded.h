/* BP2. Inverse kinematics without runtime angular functions.
 * Project absolute residuals into signed pitch windows by two dot products.
 */
INLINE int bite_check(R gap,R drop,R nl,R h,int mode,int *point) {
 if(mode<1){*point=-2;return 1;}
 *point=-1;
 R x=gap-JAW_X,y=-drop-JAW_Y,s=x*x+y*y;
 if(s<=0.)return 0;
 R limit=jawlim[mode-1];
 for(int j=0;j<21;++j){
    const R *row=jawlink[(mode-1)*21+j];
    R t=nl*row[0];
    R J=x*row[1]+y*row[2],K=y*row[1]-x*row[2];
    R div=.5/t;
    for(int i=0;i<15;++i){
        R u=dental[i][0],v=dental[i][1]*h;
        R c2=u*u+v*v;
        R cw=(s-t*t-c2)*div;
        R disc=c2-cw*cw;
        if(disc<0.)continue;
        R ca=u*row[3]-v*row[4],sa=u*row[4]+v*row[3];
        R sn=SQ(disc);
        R p=J*(t+cw)-limit*s,q=cw*ca-limit*c2;
        if(p-K*sn>=0. && q-sn*sa>=0.){*point=2*(15*j+i);return 1;}
        if(p+K*sn>=0. && q+sn*sa>=0.){*point=2*(15*j+i)+1;return 1;}
    }
 }
 return 0;
}
ENTRY void bite_checks(const R *input,int *out,int n){
 LOOP(n){
    const R *q=input+5*i;
    bite_check(q[0],q[1],q[2],q[3],(int)q[4],out+i);
 }
}
