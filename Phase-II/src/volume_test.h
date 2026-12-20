ENTRY void guard_test(const R* x,R* y,int n,const US* vals,const R* plane){
 LOOP(n){
    const R *v=x+5*i;
    y[i]=buy(vals,plane,v[0],v[1],v[2],v[3],v[4],0);
 }
}