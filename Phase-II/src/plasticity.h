/* BQ6 | noisy contemporary cues, one expression step at the start of each cohort.
 * The cue never includes a time stamp, realized fitness, or the future.
 */
#define NBIO 12
INLINE R shifted(R x,R slope,R cue){
 if(x<=0.||x>=1.||slope==0.||cue==0.)return x;
 return sigmoid(odds(x)+slope*cue);
}
INLINE R cueword(Stream s,int mode,int j,int z,const U *tot,const R *pool){
 int n=(int)tot[0],rival=(int)tot[1],small=(int)tot[2],large=(int)tot[3];
 if(mode==0)return 0.;
 if(mode==5)return 2.*(n-1.)/(CAP-1)-1.;
 if(mode==6)return 2.*land_quality(s,1)-1.;
 if(mode==7)return 2.*land_quality(s,0)-1.;
 // An eight-draw survey with replacement that excludes the current seat.
 int h=0;
 for(int a=0;a<8;++a){
    Words w=blocks(s,9000+a);
    if(mode==1){
       int ix=draw(w.a,CAP-1);
       h+=(ix+(ix>=j)<n);
    }else if(mode==2)h+=(draw(w.a,CAP)<rival);
    else if(mode==3){
       int i=(w.b>>31)?large:small;
       h+=draw(w.a,2*CAP)<i;
    }else if(mode==8){
       int total=small+large;
       if(total>0){
          int x=draw(w.a,total);
          int index=(x<small)?2*CAP+x:4*CAP+x-small;
          const R *chosen=pool+((long long)z*SPACE+index)*NG;
          h+=chosen[0]>.9162907318741551;
       }
    }else h+=(w.a>>31);
 }
 return .25*h-1.;
}
ENTRY void express(R *pool,const U *census0,const U *seeds,const R *p,R *trace,
 R *state,int gen,int action,int n){
 LOOP(n){
    int z=i/CAP,j=i%CAP,w=z/DEM;
    R *g=pool+((long long)z*SPACE+j)*NG;
    R *t=trace+i*NBIO;
    const U *nn=census0+4*z;
    if(j<(int)nn[0]){
       Stream s=stream(seeds+2*w,z%DEM,gen,j);
       R cue=cueword(s,(int)p[w*NP+C_ACTION],j,z,nn,pool);
       t[0]=g[19];t[1]=g[20];t[2]=cue;
       R value=cue*action;
       for(int a=0;a<2;++a){
          R x=t[a];R k=g[26+a];
          R u=shifted(x,k,value);
          g[19+a]=u;
          t[3+a]=u;
          t[5+a]=shifted(x,k,-.75);
          t[7+a]=shifted(x,k,.75);
          t[9+a]=sq(k);
       }
       t[11]=1.;
    }else{
       for(int k=0;k<NBIO;++k)t[k]=0.;
    }
 }
}
ENTRY void restore(R *pool,const R *trace,int n){
 LOOP(n){
    int z=i/CAP,j=i%CAP;
    R *g=pool+((long long)z*SPACE+j)*NG;
    g[19]=trace[i*NBIO];g[20]=trace[i*NBIO+1];
 }
}
ENTRY void express_stats(const R *trace,R *bank,int n){
 LOOP(n){
    int d=i/NBIO,key=i%NBIO;
    const R *t=trace+(long long)d*CAP*NBIO+key;
    R z=0.;
    for(int j=0;j<CAP;++j)z+=t[j*NBIO];
    bank[i]=z;
 }
}
ENTRY void projected_birth(const U *fert,const R *road,R *out,int n){
 LOOP(n){
    int w=i/DEM;
    const R *p=road+(long long)w*DEM*DEM;
    R mass=0.;
    for(int j=0;j<DEM;++j)mass+=p[j*DEM+(i%DEM)]*fert[4*(w*DEM+j)];
    R prob=1.-EX(-mass/(SCALE_Q*CAP));
    // Count 23-bit midpoint uniforms below prob, with strict inequality.
    int a=0,b=8388608;
    while(a<b){
       int m=(a+b)>>1;
       if((m+.5)/8388608.<prob)a=m+1;
       else b=m;
    }
    out[2*i]=CAP*((R)a/8388608.);
    out[2*i+1]=CAP*prob;
 }
}
