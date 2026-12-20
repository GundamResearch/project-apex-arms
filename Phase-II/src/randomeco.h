/* BG. Counter-based Monte Carlo. Philox4x32-10, Salmon et al. SC11.
 * One 64-bit replicate key, stream separated by deme, time, slot and draw block.
 * The conversion retains exactly 23 uniform bits centred in their cells.
 */
typedef struct {U a,b,c,d;} Words;
typedef struct {U k,l,zone,step,id;} Stream;
INLINE Stream stream(const U *key,U zone,U step,U id){
 Stream s={key[0],key[1],zone,step,id};return s;
}
INLINE U high_product(U a,U b){
#ifdef __CUDACC__
 return __umulhi(a,b);
#else
 return (U)(((unsigned long long)a*b)>>32);
#endif
}
INLINE Words blocks(Stream s,U block){
 U a=block,b=s.id,c=s.step,d=s.zone;
 U h=s.k,k=s.l;
 for(int j=0;j<10;++j){
  U x=0xd2511f53u,y=0xcd9e8d57u;
  U p=high_product(y,c)^b^h,q=y*c;
  U t=high_product(x,a)^d^k,w=x*a;
  a=p;b=q;c=t;d=w;
  h+=0x9e3779b9u;k+=0xbb67ae85u;
 }
 Words z={a,b,c,d};return z;
}
INLINE R uniform(U x){return ((R)(x>>9)+.5)*.00000011920928955078125;}
INLINE R sign1(U x){return (x>>31)?1.:-1.;}
INLINE R noise(U x){return 2.*uniform(x)-1.;}
INLINE int draw(U x,int n){return (int)high_product(x,(U)n);}
INLINE R triangular(U x){
 // Independent half-words, unit variance triangular mutation to O(2^-32).
 return (R)((int)(x&65535)-(int)(x>>16))*.00003737624729588589;
}
INLINE R reflect(R x,R lo,R hi){
 R v=(x-lo)/(hi-lo);
 return lo+(hi-lo)*(1.-ABS(v-2.*FLOOR(.5*v)-1.));
}
INLINE R odds(R p){return LN(p/(1.-p));}