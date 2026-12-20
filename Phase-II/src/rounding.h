/* Alternative census draw only. E[next | state] is unchanged.
   Parents and transmission remain stochastic. Apply after draws.h. */
static inline int stochastic_round(Source *s,double mean){
    int n=(int)floor(mean);
    return n+(unif(s)<(mean-n));
}
#define pois(s,m) stochastic_round((s),(m))
