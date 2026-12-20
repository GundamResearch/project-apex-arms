/* BP7 | counters per patch and guild. Logging never draws from a stateful RNG. */
#ifdef __CUDACC__
#define INCREASE(x) atomicAdd((x),1u)
#define HARD __device__ __noinline__
#else
#define INCREASE(x) ((*(x))++)
#define HARD static
#endif
typedef struct { U *counts; U *record; R *bank; int limit,loc,seat,gen; U step; } Archive;
HARD int test_open(R gap,R drop,R X,R H,R radius,R nl,R rh,R ax,R az,R ground,int mode,int need){
 R q[10]={gap,drop,X,H,radius,nl,rh,ax,az,ground};
 Guard sol=articulation(q,mode,0.,need);
 return sol.level;
}
INLINE void archive_gate(Archive a,int t,int pose,R gap,R drop,R X,R H,R radius,Body b,Shape shape,R ground,
 R J,R score,R load,int item,int mode,Stream stream0,const R *p,R m){
 if(a.limit==0)return;
 if(a.step>1u && blocks(stream0,1739+t).b%a.step!=0)return;
 U pos=INCREASE(a.record);
 if(pos>=(U)a.limit)return;
 R *w=a.bank+WIDTH_EVENT*(long long)pos;
 w[0]=gap;w[1]=drop;w[2]=X;w[3]=H;w[4]=radius;w[5]=b.nl;w[6]=b.rh;w[7]=shape.ax;w[8]=shape.az;w[9]=ground;
 w[10]=a.loc;w[11]=a.seat;w[12]=a.gen;w[13]=t;w[14]=item;w[15]=pose;
 w[16]=b.s;w[17]=b.al;w[18]=b.am;w[19]=b.ar;w[20]=b.ag;w[21]=score;
 w[22]=J;w[23]=pull(b,score)*p[C_CONTACT];w[24]=load;w[25]=p[C_CONTACT];w[26]=mode;w[27]=m;
}
