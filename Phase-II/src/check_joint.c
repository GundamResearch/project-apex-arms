/* Independent CP2m upper-bound audit. A scalar count of hits per build, NOT a bitset.
   For any task with binary entries, the extra score at a build is at most the union
   of the success indicators for the new pair. Apply this bound to every unassigned
   task. Multi-task counts fit uint8_t at depth <= 6. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define N 609
#define A 81
typedef struct {int x,y,gain;} Action;
typedef struct {int index,delta,cap,n;Action choices[A*A];} Group;
typedef struct {
    int m,n,k,goal;
    const uint8_t *grid;
    Group row[6];
    uint8_t left[7][N],right[7][N];
    int64_t loops,nodes;
} Solver;
static int compare(const void *s,const void *t){
    const Action *a=s,*b=t;
    if(a->gain!=b->gain)return b->gain-a->gain;
    return a->x!=b->x?a->x-b->x:a->y-b->y;
}
static inline const uint8_t *row(Solver *r,int t,int k){
    return r->grid+(t*r->k+k)*r->n;
}
static void prep(Solver *s,int t){
    Group *g=s->row+t;
    g->index=t;
    uint8_t skip[A]={0};
    int count[A]={0};
    int top=0;
    for(int a=0;a<s->k;a++){
        const uint8_t *x=row(s,t,a);
        for(int i=0;i<s->n;i++)count[a]+=x[i];
        if(count[a]>top)top=count[a];
    }
    for(int a=0;a<s->k;a++){
        const uint8_t *x=row(s,t,a);
        for(int b=s->k-1;b>=0;b--){
            if(b==a||count[b]<count[a]||(count[a]==count[b]&&b<a))continue;
            const uint8_t *y=row(s,t,b);
            int worse=0;
            for(int i=0;i<s->n;i++)worse|=x[i]>y[i];
            if(!worse){skip[a]=1;break;}
        }
    }
    for(int a=0;a<s->k;a++)if(!skip[a]){
        const uint8_t *x=row(s,t,a);
        for(int b=0;b<s->k;b++)if(!skip[b]){
            const uint8_t *y=row(s,t,b);
            int sum=0;
            for(int i=0;i<s->n;i++)sum+=x[i]|y[i];
            g->choices[g->n++]=(Action){a,b,sum};
        }
    }
    qsort(g->choices,g->n,sizeof(Action),compare);
    g->cap=g->choices[0].gain;
    g->delta=g->cap-top;
}
static int improve(Solver *s,int depth,int total,int rest,int *order){
    s->nodes++;
    if(total+rest<s->goal)return 0;
    if(depth==s->m)return total;
    Group *g=s->row+order[depth];
    rest-=g->cap;
    for(int z=0;z<g->n;z++){
        Action a=g->choices[z];
        if(total+rest+a.gain<s->goal)break;
        s->loops++;
        const uint8_t *x=row(s,g->index,a.x), *y=row(s,g->index,a.y);
        int score=0;
        for(int i=0;i<s->n;i++){
            int left=s->left[depth+1][i]=s->left[depth][i]+x[i];
            int right=s->right[depth+1][i]=s->right[depth][i]+y[i];
            score+=left>right?left:right;
        }
        if(score+rest<s->goal)continue;
        int u=improve(s,depth+1,score,rest,order);
        if(u)return u;
    }
    return 0;
}
API int reject(const uint8_t *X,int n,int m,int k,int goal,int64_t *out){
    if(n<1||n>N||m<1||m>6||k<1||k>A||goal<1)return -1;
    Solver *s=calloc(1,sizeof(Solver));
    if(!s)return -2;
    s->m=m;s->n=n;s->k=k;s->goal=goal;s->grid=X;
    int order[6],bound=0;
    for(int t=0;t<m;t++){
        prep(s,t);
        int j=t;bound+=s->row[t].cap;
        while(j>0&&s->row[order[j-1]].delta<s->row[t].delta){
            order[j]=order[j-1];j--;
        }
        order[j]=t;
    }
    int val=improve(s,0,0,bound,order);
    out[0]=s->loops;out[1]=s->nodes;out[2]=bound;
    free(s);
    return val;
}
