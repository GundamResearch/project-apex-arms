/* BP9. Low three bits hold the effective placement grade. Bits 3..10 retain
 * separate reasons, including the generosity of a tooth-only fallback. */
INLINE int encode_use(int rule,int strict,int teeth,int both,int fallback){
    int delta=both&&!teeth;
    int paid=rule==0||(strict&&(rule==1||(rule==2&&both)||(rule==3&&delta)||rule==4));
    int strength=paid&&(rule!=4||delta);
    return 8|(strict>0?16:0)|(strict>1?32:0)|(teeth?64:0)|(both?128:0)|(delta?256:0)|
        (fallback?512:0)|(strength?1024:0)|(paid?5:4);
}
ENTRY void load_checkpoint(R *queue,int *status,const R *bone,const R *cloud,const int *indices,
           const R *treatment,U *unresolved,R *storage,int limit,int n){
    LOOP(n){
        R *q=queue+29*indices[i];
        R x[33];
        int how=(int)treatment[3];
        int gate=rebuild(q,bone,cloud,x,(R*)0);
        int mouth=0,both=0;
        if(gate>0){
            LoadBT g=decode_bt(x,treatment[2]);
            P2 d=xv(-treatment[0],-treatment[1]);
            P3 f[3];int rounds;
            mouth=buffered(&g,d,0,f,&rounds);
            both=mouth==1?1:buffered(&g,d,1,f,&rounds);
        }
        int address=(int)q[11];
        if(mouth<0||both<0){
#ifdef __CUDACC__
           U where=atomicAdd(unresolved,1u);
#else
           U where=(*(unresolved))++;
#endif
           if(where<(U)limit){
               R *s=storage+35*where;
               for(int j=0;j<33;++j)s[j]=x[j];
               s[33]=gate;
               s[34]=address;
           }
           status[address]=-2;
        }else status[address]=encode_use(how,gate,mouth,both,0);
    }
}
