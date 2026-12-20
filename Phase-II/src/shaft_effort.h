/* BV5C. Accurate support vertices first. Kinematics assumes the shaft changes were
   applied upstream. Hand size stays unscaled. No digit or base muscle motion. */
ENTRY void place_arm(const R *vec,const R *planes,const R *mask,const R *phi,const R *setup,
            const R *hand,const int *ids,const int *free0,R *trial,int n){
 LOOP(n){
    const R *p=vec+24*i;
    const int *ii=ids+PHI*i;
    const R a0=setup[1],c=setup[2];
    R ax=1./a0,az=1./c,sp=high(1.,high(ax,az));
    P3v O={setup[3],setup[4],setup[5]};
    P3v J=linkpoint(O,p,1.),K=linkpoint(O,p+3,1.);
    for(int h=0;h<PHI;++h)trial[i+n*h]=0.;
    if(!free0[i]||!bone_clear(O,J,.062,planes)||!bone_clear(J,K,.047,planes)){
#ifdef __CUDACC__
        return;
#else
        continue;
#endif
    }
    int scale=n*PHI;
    for(int h=0;h<PHI;++h){
        R s=phi[4*h],co=phi[4*h+1],u=phi[4*h+2],v=phi[4*h+3];
        if(u<.4)continue;
        const R *vertex=hand+4*ii[h];
        int digit=(int)vertex[3];
        if(!digit)continue;
        P3v D=site(K,p+6,vertex,1.);
        R b=-D.y/co;
        P3v M={D.x,0.,D.z+c*b*s};
        R weight=setup[6]*b*b*b;
        if(weight>2.*7206.495718438044*9.80665||M.x-a0*b<=1.20||
           M.z-c*b<=-2.9856299999999987+.04||M.x+a0*b>=3.65||M.z+c*b>=-.12)continue;
        P3v terminal=plusp(D,K,-1.);
        if(terminal.y*u+terminal.z*v<-.20*SQ(sqv(terminal)))continue;
        P3v sh=ellipse(O,M,ax,az),el=ellipse(J,M,ax,az),wr=ellipse(K,M,ax,az);
        if(overlap(sh,el,b+.062*sp,1.)||overlap(el,wr,b+.047*sp,1.))continue;
        if(!bone_clear(K,D,.022,planes))continue;
        int test=0;
        for(int j=0;j<NFACE;++j){
           const R *w=mask+j*4;
           if(w[0]*M.x+w[1]*M.z+w[2]>b*w[3]){test=1;break;}
        }
        if(!test)continue;
        R T[6];
        joint_t(T,p+15,plusp(D,O,-1.),360.);
        joint_t(T+2,p+18,plusp(D,J,-1.),189.);
        joint_t(T+4,p+21,terminal,54.);
        R *rec=trial+i+h*n;
        rec[0]=weight;
        for(int j=0;j<6;++j)rec[(1+j)*scale]=T[j];
    }
 }
}
ENTRY void expense_arm(const R *trial,const R *phi,const R *loads,const R *model,
                      R *records,int size,int np,int n){
 LOOP(n){
    int j=i/size,id=i%size;
    const R *k=model+j*7;
    const R mu=k[0],normal=k[1],term=k[2],grip=k[3];
    const R *a=loads+9*id;
    R gravity[3],arm=0.;
    for(int m=0;m<3;++m){
        gravity[m]=a[3*m]*k[4]+a[3*m+1]*k[5]+a[3*m+2]*k[6];
        arm=high(arm,ABS(gravity[m])/term);
    }
    R span=arm>1.e-15?1./arm:1.e15;
    R best[4]={0.,0.,0.,0.};
    int choice[4]={-1,-1,-1,-1};
    int full=0,minor=0,band=0,rates=0;
    for(int h=0;h<PHI;++h){
        const R *q=trial+h*size+id;
        R W=q[0];
        if(W<=0.)continue;
        R rho=W/(9.80665*7206.495718438044);
        int small=(rho>=9./335.&&rho<=12./335.);
        R T[6];
        for(int m=0;m<3;++m){
            T[2*m]=q[(1+2*m)*size*PHI]/term;
            T[2*m+1]=(q[(2+2*m)*size*PHI]+gravity[m]*2./W)/term;
        }
        R arg=0.;
        R f=ratio_force(phi[h*4+2],phi[h*4+3],T,mu,normal*grip,&arg);
        R score=low(2.*f/W,span);
        if(score>best[0]){best[0]=score;choice[0]=h;}
        if(small && score>best[1]){best[1]=score;choice[1]=h;}
        if(score>=1.&&W>best[2]){best[2]=W;choice[2]=h;}
        if(score>=REF335&&W>best[3]){best[3]=W;choice[3]=h;}
        rates+=1;band+=small;full+=(score>=1.);minor+=(score>=REF335);
    }
    for(int m=0;m<4;++m){
        records[i+2*m*n]=best[m];
        records[i+(2*m+1)*n]=(R)choice[m];
    }
    records[i+8*n]=rates;records[i+9*n]=band;records[i+10*n]=full;records[i+11*n]=minor;
 }
}
#ifdef __CUDACC__
ENTRY void consolidate(const R *records,const int *tier,const int *mask,R *out,int size,int np){
   int idx=blockIdx.x;
   int lane=threadIdx.x;
   int group=idx%np;int q=idx/np;int rom=q%NROM,core=q/NROM;
   __shared__ R cache[12][BLOCK];
   int n=size*np;
   R top[4]={0.,0.,0.,0.};int id[4]={-1,-1,-1,-1};int count[4]={0,0,0,0};
   for(int j=lane;j<size;j+=BLOCK){
      if(tier[j]>rom||(core&&!mask[j]))continue;
      int r0=j+group*size;
      for(int a=0;a<4;++a){
         R x=records[r0+2*a*n];
         if(x>top[a]){top[a]=x;id[a]=j;}
         count[a]+=(int)records[r0+(8+a)*n];
      }
   }
   for(int a=0;a<4;++a){
      cache[a][lane]=top[a];cache[a+4][lane]=id[a];cache[a+8][lane]=count[a];
   }
   __syncthreads();
   for(int v=BLOCK/2;v>0;v>>=1){
      if(lane<v){
         for(int a=0;a<4;++a){
            R f=cache[a][lane],g=cache[a][lane+v];
            R p=cache[a+4][lane],q0=cache[a+4][lane+v];
            if(g>f||(g==f&&q0<p)){
               cache[a][lane]=g;cache[a+4][lane]=q0;
            }
            cache[a+8][lane]+=cache[a+8][lane+v];
         }
      }
      __syncthreads();
   }
   if(lane==0){
      R *dst=out+16*idx;
      for(int a=0;a<4;++a){
         int peak=(int)cache[a+4][0];
         dst[4*a]=cache[a][0];dst[4*a+1]=peak;
         dst[4*a+2]=peak<0? -1.:records[peak+group*size+(2*a+1)*n];
         dst[4*a+3]=cache[a+8][0];
      }
   }
}
#endif