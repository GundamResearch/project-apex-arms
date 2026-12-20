ENTRY void sites(const R* x,R* y,int n,const int* rows,const US* vals){
 LOOP(n){
   const R *v=x+5*i;
   y[i]=contact(rows,vals,v[0],v[1],v[2],v[3],v[4]);
 }
}
ENTRY void crown(const R* x,R* y,int n){
 LOOP(n){
    const R *v=x+NS*i;Body b=getbody(v);
    for(int j=0;j<7;++j)y[i*9+j]=pressure(b,(1.+6.*j)*b.s*b.cl);
    y[i*9+7]=pressure(b,18.);
    y[i*9+8]=pull(b,1.);
 }
}