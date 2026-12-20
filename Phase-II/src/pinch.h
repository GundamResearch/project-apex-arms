/* BV3. Mirrored contact supporting an upward share of a free object's weight.
 * Units in the archived reference, hip origin and +z up. Normal force cap per claw.
 * The output is an existence certificate at a pose in this stylized model only. */
typedef struct {R x,y,z;} P3v;
INLINE P3v plusp(P3v a,P3v b,R s){
    P3v t={a.x+s*b.x,a.y+s*b.y,a.z+s*b.z};return t;
}
INLINE P3v linkpoint(P3v a,const R *p,R s){
    P3v t={a.x+s*p[0],a.y+s*p[1],a.z+s*p[2]};return t;
}
INLINE P3v ellipse(P3v p,P3v o,R rx,R rz){
    P3v t={(p.x-o.x)*rx,p.y-o.y,(p.z-o.z)*rz};return t;
}
INLINE R sqv(P3v v){return v.x*v.x+v.y*v.y+v.z*v.z;}
INLINE int overlap(P3v p,P3v q,R r,R time){
    P3v v=plusp(q,p,-1.);
    R t=bound(-(v.x*p.x+v.y*p.y+v.z*p.z)/sqv(v),0.,time);
    return sqv(plusp(p,v,t))<r*r;
}
INLINE int free_pair(P3v p,P3v q,R rad,const R *planes){
    for(int j=0;j<NFACE;++j){
        const R *a=planes+4*j;
        if(a[0]*p.x+a[1]*p.y+a[2]*p.z+a[3]>rad &&
           a[0]*q.x+a[1]*q.y+a[2]*q.z+a[3]>rad)return 1;
    }
    return 0;
}
INLINE int bone_clear(P3v p,P3v q,R rad,const R *planes){
    if(p.y>=-rad||q.y>=-rad||!free_pair(p,q,rad,planes))return 0;
    p.y=-p.y;q.y=-q.y;
    return free_pair(p,q,rad,planes);
}
INLINE R ratio_force(R u,R v,const R *T,R mu,R N,R *arg){
    if(v+mu*u<=1.e-8)return 0.;
    R lo=(u-mu*v)/(v+mu*u),up=v-mu*u>0.?(u+mu*v)/(v-mu*u):1.e15;
    R a[7]={u/N,T[0],T[2],T[4],-T[0],-T[2],-T[4]};
    R b[7]={v/N,T[1],T[3],T[5],-T[1],-T[3],-T[5]};
    R best=1.e100,t=lo;
    for(int j=-2;j<7;++j){
      for(int k=j<0?6:j+1;k<7;++k){
        if(j>=0&&a[j]==a[k])continue;
        R x=j<0?(j==-2?lo:up):(b[k]-b[j])/(a[j]-a[k]);
        if(x<lo||x>up)continue;
        R f=(u*x+v)/N;
        for(int h=1;h<=3;++h)f=high(f,ABS(a[h]*x+b[h]));
        if(f<best){best=f;t=x;}
      }
    }
    *arg=t;
    return 1./best;
}
ENTRY void pinch(const R *input,const R *planes,const R *mask,const R *phi,const R *setup,
                const R *friction,R *result,int n){
 LOOP(n){
    const R *p=input+18*i;
    const R *T=p+12;
    R *z=result+i*PSIZE;
    for(int j=0;j<PSIZE;++j)z[j]=0.;
    const R L=setup[0],a=setup[1],c=setup[2];
    const R d=SQ(L),ax=1./a,az=1./c,sp=d*high(1.,high(ax,az));
    P3v O={setup[3],setup[4],setup[5]};
    P3v J=linkpoint(O,p,L),K=linkpoint(O,p+3,L),D=linkpoint(O,p+6,L);
    P3v terminal=plusp(D,K,-1.);
    R end=SQ(sqv(terminal));
    if(p[11]<.5||-D.y<.022*d||
       !bone_clear(O,J,.062*d,planes)||!bone_clear(J,K,.047*d,planes)||
       !bone_clear(K,D,.044*d,planes)){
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
        R b=-D.y/co;
        P3v M={D.x,0.,D.z+c*b*s};
        R weight=setup[6]*b*b*b;
        if(weight>2.*7206.495718438044*9.80665||M.x-a*b<=1.20||
           M.z-c*b<=-2.9856299999999987+.04||M.x+a*b>=3.65||M.z+c*b>=-.12)continue;
        z[1]+=1.;
        if(terminal.y*u+terminal.z*v<-.20*end)continue;
        P3v sh=ellipse(O,M,ax,az),el=ellipse(J,M,ax,az),wr=ellipse(K,M,ax,az),tip=ellipse(D,M,ax,az);
        if(overlap(sh,el,b+.062*sp,1.)||overlap(el,wr,b+.047*sp,1.)||overlap(wr,tip,b+.044*sp,.55))continue;
        z[2]+=1.;
        int test=0;
        for(int j=0;j<NFACE;++j){
           const R *w=mask+j*4;
           if(w[0]*M.x+w[1]*M.z+w[2]>b*w[3]){test=1;break;}
        }
        if(!test)continue;
        z[3]+=1.;
        R rho=weight/(9.80665*7206.495718438044);
        int band=(rho>=9./335.&&rho<=12./335.);
        z[4]+=band;
        for(int j=0;j<NCOEF;++j){
           R cap=650.*(j<NCOEF-1?1.:p[9]);
           R y=0.,f=ratio_force(u,v,T,friction[j],cap,&y);
           if(f<=0.)continue;
           R share=2.*f/weight;
           for(int slot=0;slot<=band;++slot){
              R *dst=z+5+4*(j+slot*NCOEF);
              if(share>dst[0]){
                 dst[0]=share;dst[1]=h;dst[2]=y;dst[3]=f;
              }
           }
        }
    }
 }
}
