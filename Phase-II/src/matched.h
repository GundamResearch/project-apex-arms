/* BW2. Mirror tangencies to the very same fixed mass. The original projection
   edge must be present in the triangular source. No bridging separate digits. */
INLINE int supported_point(P3v K,const R *rot,const R *hand,const UC *edges,
           const int *ids,const R *cuts,int count,int stride,
           R b,R c,int which,P3v *D,R *sine,R *cosine,int *first,int *last,R *part){
    R base=-TLIM;
    P3v prev=K;int v0=-1;
    for(int h=0;h<count;++h){
        int v1=ids[h*stride];
        P3v pt=site(K,rot,hand+4*v1,1.);
        R a=cuts[h*stride],d=h+1<count?cuts[(h+1)*stride]:TLIM;
        R r0= -pt.y;
        if(r0>0.&&r0<=b){
            R co=r0/b;
            R s=which==0?-SQ(high(0.,1.-co*co)):SQ(high(0.,1.-co*co));
            R t=s/(c*co);
            if(t>=a&&t<=d&&!(s==0.&&which==0)){
               *first=v1;*last=v1;*part=0.;*D=pt;*sine=s;*cosine=co;
               return hand[4*v1+3]>0.?1:-2;
            }
        }
        if(h>0&&((which==0&&a<0.)||(which==1&&a>0.))){
           R co=1./SQ(1.+c*c*a*a);
           R y= -co*b;
           if((prev.y<y&&y<pt.y)||(prev.y>y&&y>pt.y)){
              *first=v0;*last=v1;*part=(y-prev.y)/(pt.y-prev.y);
              *D=plusp(prev,plusp(pt,prev,-1.),*part);
              *sine=a*c*co;*cosine=co;
              if(!edges[v0*NV+v1])return -1;
              return hand[4*v1+3]>0.?2:-2;
           }
        }
        prev=pt;v0=v1;
    }
    return 0;
}
/* site index = (object*2 + sign) * stride + pose */
ENTRY void find_sites(const R *vec,const R *planes,const R *mask,const R *target,
           const R *hand,const UC *edges,const int *book,const R *cuts,const int *eligible,
           R *rows,int *code,int size,int n){
 LOOP(n){
    int index=i%size,which=(i/size)%2,obj=i/(2*size);
    const R *p=vec+24*index,*t=target+obj*8;
    P3v O={t[0],t[1],t[2]};
    P3v J=linkpoint(O,p,1.),K=linkpoint(O,p+3,1.);
    code[i]=0;
    R a=t[3],c=t[4],b=t[5],ax=1./a,az=1./c,sp=high(1.,high(ax,az));
    P3v D=K;R s=0.,co=0.,part=0.;int j=0,k=0;
    int ready=eligible[index]?supported_point(K,p+6,hand,edges,book+index+size,cuts+index,book[index],size,b,c,which,&D,&s,&co,&j,&k,&part):0;
    code[i]=ready;
    if(ready>0){
        P3v M={D.x,0.,D.z+c*b*s};
        R length=SQ(c*c*co*co+s*s),u=c*co/length,v=s/length;
        P3v terminal=plusp(D,K,-1.);
        int ok=(u>=.4-1.e-13&&s>=SLO&&s<=SHI&&M.x-a*b>1.20&&M.z-c*b>FLOOR0&&
             M.x+a*b<3.65&&M.z+c*b<-.12&&terminal.y*u+terminal.z*v>=-.2*SQ(sqv(terminal)));
        if(ok){
            P3v sh=ellipse(O,M,ax,az),el=ellipse(J,M,ax,az),wr=ellipse(K,M,ax,az);
            ok=(!overlap(sh,el,b+.062*sp,1.)&&!overlap(el,wr,b+.047*sp,1.)&&
                  bone_clear(O,J,.062,planes)&&bone_clear(J,K,.047,planes)&&bone_clear(K,D,.022,planes));
        }
        if(ok){
           ok=0;
           for(int l=0;l<NFACE;++l){
              const R *w=mask+4*l;
              if(w[0]*M.x+w[1]*M.z+w[2]>b*w[3]){ok=1;break;}
           }
        }
        if(ok){
            R T[6];
            joint_t(T,p+15,plusp(D,O,-1.),360.);
            joint_t(T+2,p+18,plusp(D,J,-1.),189.);
            joint_t(T+4,p+21,terminal,54.);
            R *y=rows+i;
            for(int l=0;l<6;++l)y[l*n]=T[l];
            y[6*n]=u;y[7*n]=v;y[8*n]=j;y[9*n]=k;y[10*n]=part;y[11*n]=s;
            y[12*n]=M.x;y[13*n]=M.z;
        }else code[i]=-3;
    }
 }
}
ENTRY void support_price(const R *row,const int *id,const R *target,const R *gravity,
             const R *cfg,R *out,int size,int samples,int n){
 LOOP(n){
    int j=i/samples,k=i%samples;
    int pos=id[k],obj=pos/(2*size);
    const R *a=gravity+9*(pos%size);const R *p=cfg+7*j;
    R W=target[8*obj+6];
    R T[6],arm=0.;
    for(int m=0;m<3;++m){
        R g=a[3*m]*p[4]+a[3*m+1]*p[5]+a[3*m+2]*p[6];
        arm=high(arm,ABS(g)/p[2]);
        T[2*m]=row[2*m*samples+k]/p[2];
        T[2*m+1]=(row[(2*m+1)*samples+k]+g*2./W)/p[2];
    }
    R y=0.,f=ratio_force(row[6*samples+k],row[7*samples+k],T,p[0],p[1]*p[3],&y);
    out[i]=low(2.*f/W,arm>1.e-15?1./arm:1.e15);
 }
}
#ifdef __CUDACC__
ENTRY void reduce_sites(const R *score,const int *id,const int *start,const int *tier,
          const int *core,R *result,int size,int samples,int nm,int no){
    int idx=blockIdx.x,lane=threadIdx.x;
    int goal=idx%nm,obj=(idx/nm)%no,rom=(idx/(nm*no))%NROM,reach=idx/(nm*no*NROM);
    R best=0.;int best_id=-1;int count=0,full=0,minor=0;
    int stop=start[obj+1];
    for(int k=start[obj]+lane;k<stop;k+=BLOCK){
       int pos=id[k]%size;
       if(tier[pos]>rom||(reach&&!core[pos]))continue;
       R s=score[goal*samples+k];
       if(s>best){best=s;best_id=k;}
       ++count;full+=s>=1.;minor+=s>=REF335;
    }
    __shared__ R cache[5][BLOCK];
    cache[0][lane]=best;cache[1][lane]=best_id;
    cache[2][lane]=count;cache[3][lane]=full;cache[4][lane]=minor;
    __syncthreads();
    for(int l=BLOCK/2;l>0;l>>=1){
       if(lane<l){
          R x=cache[0][lane],y=cache[0][lane+l];
          if(y>x||(y==x&&cache[1][lane+l]<cache[1][lane])){
             cache[0][lane]=y;cache[1][lane]=cache[1][lane+l];
          }
          for(int j=2;j<5;++j)cache[j][lane]+=cache[j][lane+l];
       }
       __syncthreads();
    }
    if(!lane)for(int j=0;j<5;++j)result[5*idx+j]=cache[j][0];
}
#endif