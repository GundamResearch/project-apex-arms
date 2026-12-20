ENTRY void neck_test(const R *input,R *output,int n){
 LOOP(n){
    const R *q=input+5*i;R *y=output+5*i;
    for(int j=1;j<5;++j)y[j]=0.;
    y[0]=arm_bite(q[0],q[1],q[2],q[3],(int)q[4],y+1);
 }
}
