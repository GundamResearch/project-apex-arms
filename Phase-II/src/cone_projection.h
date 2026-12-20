/* BZ2. Integer support of the linear model over every point and box corner.
   k is the 6 x 4 matrix of coefficients for the intercept and five slopes.
   All cumulative products are checked against a stronger bound in Python. */
ENTRY int64_t linear_support(const int64_t *RESTRICT v,const int64_t *RESTRICT k,int n){
    int64_t best=-INT64_MAX;
    for(int i=0;i<n;i++){
        const int64_t x=v[i*3],y=v[i*3+1],z=v[i*3+2];
        int64_t s=k[0]+k[1]*x+k[2]*y+k[3]*z;
        for(int j=4;j<24;j+=4){
            int64_t r0=k[j]+k[j+1]*x+k[j+2]*y+k[j+3]*z;
            s+=r0<0?-r0:r0;
        }
        best=s>best?s:best;
    }
    return best;
}
