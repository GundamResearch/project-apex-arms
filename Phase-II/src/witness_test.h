ENTRY void test_proof(const R *x,R *out,int* best,int n,const int *grid,const R *plane,const R *arm,const R *config){
 LOOP(n){
    const R *v=x+5*i;Shape g=build_shape(grid,plane,arm,config);
    int id;
    out[i]=grip_site(g,v[0],v[1],v[2],v[3],v[4],&id);
    best[i]=id;
 }
}