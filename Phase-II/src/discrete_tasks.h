/* CU. Partition 8 x 2^23 equiprobable (task bin, capture rank) cells.
   This is a permutation within a bite at fixed state, not an average meal. */
#define N_RANK 8388608u
INLINE U cardinality(R p){
 return (U)(-FLOOR(r(.5)-r(8388608.)*p));
}
INLINE U prioritized(U k,U a,U b,U j,U v){
 // k bins of b (double) then 8-k bins of a (single)
 U first=j<k;
 U win=first?b:a;
 U span=(v<win)?win:N_RANK-win;
 U prior=(v<win)?0u:k*b+(8u-k)*a;
 U flags=first?0u:(v<win?k*b:k*(N_RANK-b));
 U within=first?j:j-k;
 return prior+flags+within*span+(v<win?v:v-win);
}
INLINE U split_flags(U k,U a,U b,U rank){
 U cut=k*b+(8u-k)*a;
 U won=rank<cut;
 U dual=won?(rank<k*b):(rank-cut<k*(N_RANK-b));
 return 2u*won+dual;
}
ENTRY void ranked_pairs(const U *input,U *result,int n){
 LOOP(n){
   const U *q=input+5*i; U *x=result+4*i;
   U k=q[0],a=q[1],b=q[2],j=q[3],v=q[4];
   U r1=prioritized(k,a,b,j,v);
   x[0]=r1;x[1]=split_flags(k,a,b,r1);x[2]=split_flags(k,a,b,8u*v+j);
   x[3]=cardinality(((R)v+.5)/8388608.);
 }
}
