/* CL4. Propagate the conditional expected payoff of a rounded finite-memory policy.
   values at the next horizon come from actual action choice and two transition rows.
   The hidden state is conditioned on, only policy actions use the rounded posterior. */
ENTRY void evaluate_controller(int b,int n,int m,int g,int horizon,
 const int * RESTRICT act,const int * RESTRICT lo,const double * RESTRICT highprob,
 const double * RESTRICT observations,double * RESTRICT work,double * RESTRICT ans){
 LOOP(b){
  double *v=work+2*g*i;
  const double *o=observations+n*m*i;
  for(int t=0;t<horizon;t++){
    double *out=work+2*g*i+((t+1)%2)*g;
    for(int j=0;j<g;j++){
       double x=0.;
       for(int k=0;k<n;k++){
           int a=act[t*g*n+j*n+k];
           int index=2*((j*n+k)*m+a);
           double p=o[k*m+a];
           int l=lo[index],h=lo[index+1];
           double q=v[l]+highprob[index]*(v[l+1]-v[l]);
           double y=v[h]+highprob[index+1]*(v[h+1]-v[h]);
           x+=q+p*(1.+y-q);
       }
       out[j]=x/n;
    }
    v=out;
  }
  ans[i]=v[g/2]/horizon;
 }
}