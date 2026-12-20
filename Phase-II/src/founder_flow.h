/* CD. Frozen-history recurrences on 8 * 64 slots. CPU only.
 * slot indices are stable only within a particular census.
 * No genealogical calculations feed back into the ecosystem.
 */
#include <string.h>
#include <stdlib.h>
typedef unsigned long long Mask64;
#define SZ 512
#define SIDE 8
#define NTRAIT 28
typedef struct {
    double H[SZ][SZ];
    US allele[SZ][NTRAIT];
    US shadow[SZ][NTRAIT];
    Mask64 ancestors[SZ][SIDE];
} StageD;
static inline int nbits(const Mask64 *a){
    int total=0;
    for(int j=0;j<SIDE;++j)total+=__builtin_popcountll(a[j]);
    return total;
}
/* Previous and next matrices refer to the probability of matching origins
 * for weighted draws with replacement inside each of the 8 regional demes. */
static double passage(const U *n,const U *links,const double *w,double q[8][8],int count){
    double B[8][8]={{0.}},increment[8]={0.},sums[8]={0.};
    double cum[8]={0.},every=0.,corr=0.,copy[8][8]={{0.}};
    for(int d=0;d<8;++d){
        U m=n[d];
        if(!m)continue;
        if(w!=NULL)for(U j=0;j<m;++j)sums[d]+=w[d*64+j];
        for(U j=0;j<m;++j){
            int i=d*64+j;
            double weight=(sums[d]>0.)?w[i]:1./m;
            if(links==NULL){
                increment[d]+=weight*weight;
                corr+=1.;
            }else{
                int s=links[3*i]/64;
                B[d][s]+=weight;
                increment[d]+=weight*weight*(1.-q[s][s]);
                cum[s]+=1.;
                corr+=1.-q[s][s];
            }
        }
    }
    for(int s=0;s<8;++s){
        for(int r0=0;r0<8;++r0){
            every+=cum[s]*q[s][r0]*cum[r0];
            for(int d=0;d<8;++d)copy[d][r0]+=B[d][s]*q[s][r0];
        }
    }
    for(int d=0;d<8;++d)for(int e=0;e<8;++e){
        double v=(d==e)?increment[d]:0.;
        for(int s=0;s<8;++s)v+=copy[d][s]*B[e][s];
        q[d][e]=v;
    }
    return (every+corr)/((double)count*count);
}
ENTRY int founder_flow(const U *numbers,const U *link,const double *prob,const R *launch,
         const U *blind,const int *times,int number,double *summary,double *traits,int total){
    StageD *a=(StageD *)calloc(1,sizeof(StageD));
    StageD *b=(StageD *)calloc(1,sizeof(StageD));
    if(!a||!b){free(a);free(b);return 1;}
    double uniform[8][8]={{0.}},weighted[8][8]={{0.}};
    int index=0,err=0;
    for(int t=0;t<=total&&index<number;++t){
        const U *n=numbers+8*t;
        const U *e=t?link+(t-1)*SZ*3:NULL;
        const double *w=t<total?prob+t*SZ:NULL;
        int live[SZ],role0[SZ],role1[SZ],m=0;
        for(int d=0;d<SIDE;++d){
            if(n[d]>64){err=2;goto end;}
            for(int j=0;j<(int)n[d];++j){
                int i=64*d+j;
                live[m++]=i;
                if(t==0){
                    for(int g=0;g<NTRAIT;++g){
                        b->allele[i][g]=b->shadow[i][g]=i;
                    }
                    b->ancestors[i][d]=1ull<<j;
                }else{
                    int u=e[3*i],v=e[3*i+1];
                    if(u<0||u>=SZ||v<0||v>=SZ||u/64!=v/64||
                       u%64>=n[u/64-8]||v%64>=n[v/64-8]){
                         err=3;goto end;
                    }
                    role0[m-1]=u;role1[m-1]=v;
                    for(int h=0;h<SIDE;++h)
                        b->ancestors[i][h]=a->ancestors[u][h]|a->ancestors[v][h];
                    U code=e[3*i+2],alt=blind[(t-1)*SZ+i];
                    for(int g=0;g<NTRAIT;++g){
                        b->allele[i][g]=a->allele[(code>>g)&1?u:v][g];
                        b->shadow[i][g]=a->shadow[(alt>>g)&1?u:v][g];
                    }
                }
            }
        }
        if(!m)break;
        if(t==0){
            for(int j=0;j<m;++j)b->H[live[j]][live[j]]=1.;
        }else{
            for(int ii=0;ii<m;++ii){
                int i=live[ii],u=role0[ii],v=role1[ii];
                double *out=b->H[i],*x=a->H[u],*y=a->H[v];
                for(int jj=0;jj<m;++jj){
                    int p=role0[jj],q=role1[jj];
                    out[live[jj]]=.25*((x[p]+y[p])+(x[q]+y[q]));
                }
                out[i]=1.;
            }
        }
        double hu=passage(n,e,NULL,uniform,m);
        double hw=passage(n,e,w,weighted,m);
        if(t==times[index]){
            double *y=summary+14*index;
            Mask64 gen[SIDE]={0},any[SIDE]={0};
            int na=0,nc=0;
            double both=0.;
            for(int ii=0;ii<m;++ii){
                int i=live[ii];
                Mask64 own[SIDE]={0};
                for(int g=0;g<NTRAIT;++g){
                    int p=b->allele[i][g];
                    own[p/64]|=1ull<<(p%64);
                }
                for(int h=0;h<SIDE;++h){
                    if(own[h]&~b->ancestors[i][h]){err=4;goto end;}
                    gen[h]|=b->ancestors[i][h];any[h]|=own[h];
                }
                na+=nbits(b->ancestors[i]);nc+=nbits(own);
                for(int jj=0;jj<m;++jj)both+=b->H[i][live[jj]];
            }
            double ha=0.,hs=0.,div=0.,sd=0.,inv=0.,fixed=0.;
            for(int g=0;g<NTRAIT;++g){
                U draws[SZ]={0},altdraws[SZ]={0};
                int c=0,cv=0;
                double z=0.,zv=0.,sum=0.;
                for(int ii=0;ii<m;++ii){
                    int i=live[ii];
                    int p=b->allele[i][g],q=b->shadow[i][g];
                    c+=!draws[p];cv+=!altdraws[q];
                    z+=2.*draws[p]+1.;zv+=2.*altdraws[q]+1.;
                    ++draws[p];++altdraws[q];
                    sum+=launch[p*NTRAIT+g];
                }
                z/=m*m;zv/=m*m;
                double *r0=traits+5*(index*NTRAIT+g);
                r0[0]=z;r0[1]=c;r0[2]=sum/m;r0[3]=zv;r0[4]=cv;
                ha+=z;div+=c;inv+=1./z;fixed+=(c==1);
                hs+=zv;sd+=cv;
            }
            y[0]=m;y[1]=hu;y[2]=hw;y[3]=both/(m*m);y[4]=ha/NTRAIT;
            y[5]=nbits(gen);y[6]=nbits(any);y[7]=(double)na/m;y[8]=(double)nc/m;
            y[9]=div/NTRAIT;y[10]=inv/NTRAIT;y[11]=fixed;
            y[12]=hs/NTRAIT;y[13]=sd/NTRAIT;
            ++index;
        }
        StageD *old=a;a=b;b=old;
    }
end:
    free(a);free(b);
    return err;
}
