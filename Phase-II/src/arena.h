/* BH. Independent cohorts, finite paired observation and shared food.
 * The host and device see the same counter coordinates and same summation tree.
 * A coordinate is [world key, local deme, demographic update, parent slot, block].
 */
#define PRED (2*CAP)
#define PREY (4*CAP)
#define SPACE (6*CAP)
#define ITEMS 38
#define BILL 16
#define HT 9
#define SCALE_Q 16384
#define RECORD 2
#ifdef __CUDACC__
 #define BLOCKLOOP(sz) int z=blockIdx.x; if(z>=sz)return;
 #define TEAM(sz) for(int ii=threadIdx.x;ii<(sz);ii+=blockDim.x)
 #define TEAMLEAD if(!threadIdx.x)
 #define COMMON __shared__
 #define LOCK __syncthreads()
 #define ADDU(x) atomicAdd(&(x),1u)
 #define WIDTH 1
 #define ECON 1
#else
 #define BLOCKLOOP(sz) for(int z=0;z<(sz);++z)
 #define TEAM(sz) for(int ii=0;ii<(sz);++ii)
 #define TEAMLEAD
 #define COMMON
 #define LOCK ((void)0)
 #define ADDU(x) (++(x))
 #define WIDTH 2
 #define ECON 0
#endif
INLINE int offset(int j){return j==0?0:(j==1?CAP:(j==2?2*CAP:4*CAP));}
INLINE int census(int j){return j<2?CAP:2*CAP;}
INLINE int lineage(int i){return (i<CAP)?0:(i<2*CAP?1:(i<4*CAP?2:3));}
INLINE R words_at(Words q,int j){return triangular(j==0?q.a:(j==1?q.b:(j==2?q.c:q.d)));}
INLINE R diet_ratio(Herb h,R a,R b){
 return (a*h.vegetation0+b*h.vegetation1)/h.need;
}
INLINE U qweight(R v){return (U)FLOOR(bound(v,0.,128.)*SCALE_Q+.5);}
ENTRY void start_life(const R *init,const U *pop,const U *key,const R *config,R *pool,int n){
 LOOP(n){
    int slot=i%SPACE,z=i/SPACE,k=lineage(slot),w=z/DEM;
    R *g=pool+(long long)i*NG;
    int live=slot-offset(k)<(int)pop[z*4+k];
    if(!live){
       for(int j=0;j<NG;++j)g[j]=0.;
    }else{
       Stream s=stream(key+2*w,z%DEM,0xffffffffu,slot);
       const R *codes=init+((w*4+k)*NG)*4;
       R breadth=config[w*NP+C_SPREAD];
       for(int j=0;j<NG;j+=4){
          Words a=blocks(s,500+j);
          for(int l=0;l<4&&l+j<NG;++l){
             const R *b=codes+(j+l)*4;
             R x=b[0];
             if(b[3]>0.)x=reflect(x+words_at(a,l)*b[3]*breadth,b[1],b[2]);
             g[j+l]=x;
          }
       }
    }
 }
}
typedef struct {
 const R *gene;
 Body b;
 Life l;
 Memory m;
 Stream s;
 Record acc;
 int alive;
} Agent;
INLINE void prepare_actor(Agent *u,const R *pool,int alive,const U *key,int z,int gen,int slot,const R *env,Habitat h,const R *p){
 u->alive=alive;
 u->gene=pool+(long long)(z*SPACE+slot)*NG;
 u->s=stream(key,z%DEM,gen,slot);
 if(alive){
   u->b=getbody(u->gene);
   u->l=demand(u->b,u->gene,env,h,p);
 }
}
INLINE Update hunt(Agent *a,int t,int n0,int n1,const R *prey,const R *p,Habitat env,Shape shape,
                   U *pressure,int *victim,R *claim){
 Update none={-1,0.};
 if(!a->alive)return none;
 Words y=blocks(a->s,2000+t);
 int k0=draw(y.a,n0),k1=2*CAP+draw(y.b,n1);
 Herb A=herbivore(prey+(long long)k0*NG,env,p);
 Herb B=herbivore(prey+(long long)k1*NG,env,p);
 fade(&a->m,a->gene[20]);
 Trial w=act(a->gene,p,env,shape,a->b,a->l,a->m,a->s,t,A,B,(R)n0/(2*CAP),(R)n1/(2*CAP));
 score_event(&a->acc,w,t);
 if(w.stage==4){
    int target=w.prey==0?k0:k1;
    ADDU(pressure[target]);
    *victim=target;*claim=w.meat;
 }else{
    *victim=-1;*claim=0.;
 }
 return reward(w,a->l,p,a->s,t);
}
ENTRY void encounter(const R *genome,const U *pop,const U *keys,const R *e0,const R *pars,
 const int *grid,const R *plane,const R *poses,const R *spec,U *hits,int *victim,R *claim,
 R *report,int gen,int patches){
 LOOP(patches*PRED/WIDTH){
    int z=i/(PRED/WIDTH),slot=i%(PRED/WIDTH)*WIDTH,w=z/DEM,k=slot/CAP;
    const U *nn=pop+4*z;
    const R *p=pars+NP*w;
    const R *e=e0+NE*z;
    const R *prey=genome+(long long)(z*SPACE+PRED)*NG;
    int n0=nn[2],n1=nn[3];
    int alive=slot%CAP<(int)nn[k];
#ifndef __CUDACC__
    if(!alive)continue;
#endif
    Habitat h=terrain(e,p);
    Shape shape=build_shape(grid,plane,poses,spec);
    Agent v[WIDTH]={0};
    for(int j=0;j<WIDTH;++j){
       prepare_actor(&v[j],genome,slot%CAP+j<(int)nn[k],keys+2*w,z,gen,slot+j,e,h,p);
    }
    for(int t=0;t<TURNS;++t){
       Update q[WIDTH];
       for(int j=0;j<WIDTH;++j){
          long long r=((long long)z*TURNS+t)*PRED+slot+j;
          q[j]=hunt(&v[j],t,n0,n1,prey,p,h,shape,hits+z*PREY,victim+r,claim+r);
       }
#ifdef __CUDACC__
       Update b;
       b.arm=__shfl_xor_sync(0xffffffffu,q[0].arm,1);
       b.value=__shfl_xor_sync(0xffffffffu,q[0].value,1);
       if(v[0].alive)absorb(&v[0].m,q[0],b,v[0].gene,p);
#else
       for(int j=0;j<WIDTH;++j)if(v[j].alive)absorb(&v[j].m,q[j],q[1-j],v[j].gene,p);
#endif
    }
    for(int j=0;j<WIDTH;++j)if(v[j].alive){
       R *y=report+((long long)z*PRED+slot+j)*ITEMS;
       Life l=v[j].l;
       R need=l.daily*TURNS*p[C_DAYS]+v[j].acc.actJ;
       summary(v[j].acc,l,need,0.,0.,y);
       y[32]=l.delay+l.repair;
       y[33]=l.neural;
       y[34]=v[j].b.kg;
       y[35]=v[j].gene[25];
    }
 }
}