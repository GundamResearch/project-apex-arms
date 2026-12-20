/* BQ10. Before development. Inputs in {0,1,...,8} via original eight draws. */
ENTRY void rival_poll(const U *pop,const U *seeds,const U *outside,U *own,U *ext,int gen,int n){
 LOOP(n){
    int z=i/CAP,j=i%CAP,w=z/DEM;
    int a=pop[z*4+1],b=outside[(w^1)*DEM+z%DEM];
    U x=0u,y=0u;
    if(j<(int)pop[z*4]){
        Stream s=stream(seeds+2*w,z%DEM,gen,j);
        Stream t=stream(seeds+2*(w^1),z%DEM,gen,j);
        for(int k=0;k<8;++k){
            x+=draw(blocks(s,9000+k).a,CAP)<a;
            y+=draw(blocks(t,9000+k).a,CAP)<b;
        }
    }
    own[i]=x;ext[i]=y;
 }
}
/* One team covers one world. Two independent random key words with exact tie break.
   Sort only living seats, then scatter the measured survey to the seat at its rank. */
#define WIDE (DEM*CAP)
ENTRY void exchange_cue(const U *pop,const U *seeds,const U *own,U *recipient,int gen,int round,int local,int n){
 BLOCKLOOP(n){
    COMMON U key[WIDE];
    COMMON U other[WIDE];
    COMMON int size[DEM];
    COMMON int start[DEM+1];
    TEAMLEAD {
        start[0]=0;
        for(int k=0;k<DEM;++k){
            size[k]=pop[4*(z*DEM+k)];
            start[k+1]=start[k]+size[k];
        }
    }
    LOCK;
    TEAM(WIDE){
        int loc=ii/CAP;
        int j=ii%CAP;
        recipient[z*WIDE+ii]=0;
        if(j<size[loc]){
            int r0=start[loc]+j;
            Stream s=stream(seeds+2*z,loc,gen,j);
            Words x=blocks(s,9600+16*local+round);
            key[r0]=x.a;other[r0]=x.b;
        }
    }
    LOCK;
    TEAM(WIDE){
        int loc=ii/CAP,j=ii%CAP;
        if(j<size[loc]){
            int a=local?start[loc]:0,b=local?start[loc+1]:start[DEM];
            int id=start[loc]+j;
            U x=key[id];int rank=a;
            for(int k=a;k<b;++k){
                U l=key[k];
                rank+=l<x || (l==x && (other[k]<other[id] || (other[k]==other[id] && k<id)));
            }
            int target=loc;
            if(!local){
                target=0;while(target+1<DEM && start[target+1]<=rank)++target;
            }
            recipient[z*WIDE+target*CAP+rank-start[target]]=own[z*WIDE+ii];
        }
    }
 }
}
ENTRY void apply_signal(R *pool,const U *pop,const U *signal,R *trace,int action,int n){
 LOOP(n){
    int z=i/CAP,j=i%CAP,w=z/DEM;
    R *g=pool+((long long)z*SPACE+j)*NG;
    R *t=trace+i*NBIO;
    if(j<(int)pop[4*z]){
        R cue=.25*signal[i]-1.;
        if(action==1)cue=0.;
        else if(action==2)cue=-.75;
        else if(action==3)cue=-1.;
        else if(action==4)cue=2.*pop[4*z+1]/CAP-1.;
        else if(action==5)cue+=.75;
        else if(action==6){
            int s=0,n0=0;
            for(int k=0;k<DEM;++k){
                int loc=w*DEM+k,m=pop[4*loc];
                s+=m*pop[4*loc+1];n0+=m;
            }
            cue=2.*s/(CAP*n0)-1.;
        }else if(action==7)cue=-cue;
        else if(action==8)cue-=2.*pop[4*z+1]/CAP-1.;
        t[0]=g[19];t[1]=g[20];t[2]=cue;
        for(int a=0;a<2;++a){
            R k=g[26+a],x=t[a];
            R u=shifted(x,k,cue);
            g[19+a]=u;t[3+a]=u;
            t[5+a]=shifted(x,k,-.75);t[7+a]=shifted(x,k,.75);t[9+a]=sq(k);
        }
        t[11]=1.;
    }else{
        for(int k=0;k<NBIO;++k)t[k]=0.;
    }
 }
}
/* Simultaneous census of all nine signal bins for a direct histogram audit. */
ENTRY void cue_hist(const U *pop,const U *data,U *out,int n){
 LOOP(n){
    U bins[9]={0,0,0,0,0,0,0,0,0};
    int live=pop[i*4];
    for(int j=0;j<live;++j)bins[data[i*CAP+j]]++;
    for(int j=0;j<9;++j)out[i*9+j]=bins[j];
 }
}
