/* BV4B. Construct a bilateral pair of externally tangent contacts on the frozen hand.
   The side on y<0 carries an inward unit normal (0,u,v).
   Keeping strict arithmetic in the support argmax makes ties reproducible. */
ENTRY void supportid(const R *a,const R *proj,const R *hand,int *ids,int n){
 LOOP(n){
    const int j=i/PHI,h=i-j*PHI;
    const R *b=a+j*24+6;
    R u=proj[4*h+2],v=proj[4*h+3];
    R px=b[3]*u+b[6]*v,py=b[4]*u+b[7]*v,pz=b[5]*u+b[8]*v;
    R top=-1.e20;int m=-1;
    for(int k=0; k<NV; ++k){
        const R *q=hand+4*k;
        R val=q[0]*px+q[1]*py+q[2]*pz;
        if(val>top){top=val;m=k;}
    }
    ids[i]=m;
 }
}
INLINE P3v site(P3v K,const R *rot,const R *d,R L){
    P3v P=K;
    P.x+=L*(rot[0]*d[0]+rot[1]*d[1]+rot[2]*d[2]);
    P.y+=L*(rot[3]*d[0]+rot[4]*d[1]+rot[5]*d[2]);
    P.z+=L*(rot[6]*d[0]+rot[7]*d[1]+rot[8]*d[2]);
    return P;
}
INLINE void joint_t(R *dst,const R *axis,P3v arm,R cap){
    dst[0]=(axis[2]*arm.x-axis[0]*arm.z)/cap;
    dst[1]=(axis[0]*arm.y-axis[1]*arm.x)/cap;
}
ENTRY void tangent(const R *a,const R *planes,const R *mask,const R *phi,const R *setup,
            const R *friction,const R *hand,const int *ids,R *result,int n){
 LOOP(n){
    const R *p=a+24*i;
    const int *ii=ids+PHI*i;
    R *z=result+i*TSIZE;
    for(int j=0;j<TSIZE;++j)z[j]=0.;
    const R L=setup[0],a0=setup[1],c=setup[2];
    const R d=SQ(L),ax=1./a0,az=1./c,sp=d*high(1.,high(ax,az));
    P3v O={setup[3],setup[4],setup[5]};
    P3v J=linkpoint(O,p,L),K=linkpoint(O,p+3,L);
    P3v edge=site(K,p+6,hand+4*ii[IZERO],L);
    if(edge.y>=-.002||!bone_clear(O,J,.062*d,planes)||!bone_clear(J,K,.047*d,planes)){
#ifdef __CUDACC__
        return;
#else
        continue;
#endif
    }
    z[0]=1.;
    for(int h=0;h<PHI;++h){
        R s=phi[4*h],co=phi[4*h+1],u=phi[4*h+2],v=phi[4*h+3];
        if(u<.4)continue;
        const R *vertex=hand+4*ii[h];
        int digit=(int)vertex[3];
        P3v D=site(K,p+6,vertex,L);
        R b=-D.y/co;
        P3v M={D.x,0.,D.z+c*b*s};
        R weight=setup[6]*b*b*b;
        if(weight>2.*7206.495718438044*9.80665||M.x-a0*b<=1.20||
           M.z-c*b<=-2.9856299999999987+.04||M.x+a0*b>=3.65||M.z+c*b>=-.12)continue;
        z[1]+=1.;
        P3v terminal=plusp(D,K,-1.);
        if(terminal.y*u+terminal.z*v<-.20*SQ(sqv(terminal)))continue;
        P3v sh=ellipse(O,M,ax,az),el=ellipse(J,M,ax,az),wr=ellipse(K,M,ax,az);
        if(overlap(sh,el,b+.062*sp,1.)||overlap(el,wr,b+.047*sp,1.))continue;
        if(!bone_clear(K,D,.022*d,planes))continue;
        z[2]+=1.;
        int test=0;
        for(int j=0;j<NFACE;++j){
           const R *w=mask+j*4;
           if(w[0]*M.x+w[1]*M.z+w[2]>b*w[3]){test=1;break;}
        }
        if(!test)continue;
        z[3+digit]+=1.;
        R rho=weight/(9.80665*7206.495718438044);
        int band=(rho>=9./335.&&rho<=12./335.);
        z[6+digit]+=band;
        R T[6];
        joint_t(T,p+15,plusp(D,O,-1.),360.*L);
        joint_t(T+2,p+18,plusp(D,J,-1.),189.*L);
        joint_t(T+4,p+21,terminal,54.*L);
        for(int j=0;j<NCOEF;++j){
            R y=0.,f=ratio_force(u,v,T,friction[j],650.,&y);
            if(f<=0.)continue;
            R share=2.*f/weight;
            if(j==1){
               for(int m=0;m<2;++m){
                   R *rec=z+9+24*NCOEF+5*(digit*2+m);
                   if(share>=(m==0?1.:REF335) && weight>rec[0]){
                       rec[0]=weight;rec[1]=share;rec[2]=h;rec[3]=y;rec[4]=f;
                   }
               }
            }
            for(int slot=0;slot<=band;++slot){
               R *dst=z+9+4*(j+NCOEF*(slot+2*digit));
               if(share>dst[0]){dst[0]=share;dst[1]=h;dst[2]=y;dst[3]=f;}
            }
        }
    }
 }
}