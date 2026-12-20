/* BU. Observe focal parents, then replay quantitative markers on the realized
 * locus-specific genealogy. This program never writes to the ecological state. */
#define FOCAL (CAP*DEM)
#define MGEN 8
#define DROPS 25
#define FIXED_EDGES 16
#define WIDTH_RESULT 29
INLINE int position_bu(int j){
    return j<4?j+3:(j<7?j+15:24);
}
INLINE U encode_bu(int a,int b,U choose){
    U picks=((choose>>3)&15u)|(((choose>>19)&7u)<<4)|(((choose>>24)&1u)<<7);
    return 0x80000000u|((U)a)|(((U)b)<<9)|(picks<<18);
}
INLINE int branch_bu(U edges,U choose,int gene){
    return (int)(((choose>>gene)&1u)?(edges&511u):((edges>>9)&511u));
}
INLINE long long destination_bu(int slot,int j,int r0){
    return ((long long)slot*MGEN+j)*DROPS+r0;
}
/* Start at the same pre-assignment seats even when the animal is relocated. */
ENTRY void markers(const U *ancestry,const U *homes,const U *keys,const R *pars,
                        const R *recipe,const R *before,R *out,int step,int n){
    LOOP(n){
        int idx=i/DROPS,copy=i%DROPS,w=idx/FOCAL;
        U address=step<0?homes[idx]:ancestry[idx];
#ifdef __CUDACC__
        if((address>>31)==0u)return;
#else
        if((address>>31)==0u)continue;
#endif
        int site=step<0?(int)(address&511u):idx%FOCAL;
        Stream s=stream(keys+2*w,site/CAP,(U)step,site%CAP);
        const R *code=recipe+w*4*NG*4;
        const R *p=pars+w*NP;
        U choose=address>>18;
        U key=30100+(U)copy*4;
        if(copy>FIXED_EDGES)choose=blocks(s,key+2).a;
        Words lo=blocks(s,key),hi=blocks(s,key+1);
        for(int j=0;j<MGEN;++j){
            int g=position_bu(j);
            const R *c=code+4*g;
            R a=c[0];
            if(step>=0){
                int from=w*FOCAL+branch_bu(address,choose,j);
                a=before[destination_bu(from,j,copy)];
            }
            R noise=words_at(j<4?lo:hi,j&3);
            if(copy==0){
                Words raw=blocks(s,(step<0?500:7020)+(g&~3));
                noise=words_at(raw,g&3);
            }
            R amp=step<0?c[3]*p[C_SPREAD]:p[C_MUT]*c[3];
            R next=reflect(a+amp*noise,c[1],c[2]);
            out[destination_bu(idx,j,copy)]=next;
        }
    }
}
ENTRY void compare_bu(const R *d,const R *animal,const U *latest,R *err,int n){
    LOOP(n){
        int slot=i/MGEN,g=i%MGEN;
        err[i]=0.;
        if((latest[slot]>>31)!=0u){
            long long idx=(long long)(slot/CAP)*SPACE+slot%CAP;
            err[i]=ABS(d[(long long)i*DROPS]-animal[idx*NG+position_bu(g)]);
        }
    }
}
ENTRY void report_bu(const R *a,const U *latest,const R *recipe,R *out,int n){
    LOOP(n){
        int w=i/DROPS,copy=i%DROPS;
        const R *grid=recipe+w*4*NG*4;
        R v[WIDTH_RESULT]={0.};
        R cond=0.,among=0.,joint=0.,base=0.,intelligence=0.;
        int nsites=0,all=0;
        for(int j=0;j<DEM;++j){
            int occ=0;
            R L=0.,A=0.,G=0.,near=0.,direct=0.,u=0.,z=0.,m=0.;
            for(int k=0;k<CAP;++k){
                int slot=w*FOCAL+j*CAP+k;
                if((latest[slot]>>31)==0u)break;
                ++occ;
                R r0[MGEN];
                for(int b=0;b<MGEN;++b){
                    r0[b]=a[destination_bu(slot,b,copy)];
                    v[b]+=r0[b];
                    const R *q=grid+4*position_bu(b);
                    v[b+8]-=cos(3.14159265358979323846*((r0[b]-q[1])/(q[2]-q[1])));
                }
                L+=EX(r0[0]);A+=EX(r0[1]);G+=EX(r0[3]);
                u+=r0[0];z+=r0[1];
                direct+=r0[0]>.22314355131420976&&r0[1]>.18232155679395459&&r0[3]>0.;
                m+=r0[4]>.3&&r0[5]>.5;
                near+=r0[0]>.09531017980432493&&r0[1]>.09531017980432493;
                v[22]+=r0[0]<-.22314355131420976;
                v[23]+=r0[0]*r0[0];
            }
            if(occ){
                all+=occ;nsites++;
                v[16]+=L;v[17]+=A;v[18]+=G;
                v[19]+=direct;v[20]+=m;v[21]+=near;
                among+=direct/occ;intelligence+=m/occ;
                joint+=L>=1.25*occ&&A>=1.20*occ&&G>occ;
                base+=u>.09531017980432493*occ&&z>.09531017980432493*occ;
                cond+=u*u/occ;
            }
        }
        if(all){
            for(int j=0;j<24;++j)v[j]/=all;
            v[24]=among/nsites;v[25]=intelligence/nsites;v[26]=joint/nsites;v[27]=base/nsites;
            v[28]=cond/all-v[0]*v[0];
        }
        for(int j=0;j<WIDTH_RESULT;++j)out[(long long)i*WIDTH_RESULT+j]=v[j];
    }
}
/* Backward count of terminal copies in each ancestral seat, exact integer arithmetic. */
ENTRY void trees_bu(const U *edges,const U *latest,U *out,int depth,int stride,int groups){
    BLOCKLOOP(groups){
        int w=z/MGEN,g=z%MGEN;
        COMMON U member[2*FOCAL],squares,distinct;
        TEAM(FOCAL){member[ii]=latest[w*FOCAL+ii]>>31;}
        LOCK;
        for(int step=depth;step>=0;--step){
            U *a=member+((depth-step)&1)*FOCAL;
            U *b=member+((depth-step+1)&1)*FOCAL;
            TEAM(FOCAL){b[ii]=0;}
            TEAMLEAD{squares=0;distinct=0;}
            LOCK;
            TEAM(FOCAL){
                U weight=a[ii];
                if(weight){
                    ADDU(distinct);
#ifdef __CUDACC__
                    atomicAdd(&squares,weight*weight);
#else
                    squares+=weight*weight;
#endif
                    if(step>0){
                        U entry=edges[(long long)(step-1)*stride+w*FOCAL+ii];
                        int j=branch_bu(entry,entry>>18,g);
#ifdef __CUDACC__
                        atomicAdd(b+j,weight);
#else
                        b[j]+=weight;
#endif
                    }
                }
            }
            LOCK;
            TEAMLEAD{
                long long k=((long long)z*(depth+1)+step)*2;
                out[k]=squares;out[k+1]=distinct;
            }
            LOCK;
        }
    }
}
