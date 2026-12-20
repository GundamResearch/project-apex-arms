ENTRY void checkbody(const R* x,R* y,int n){
 LOOP(n){
  Body b=getbody(x+i*NS);
  R *u=y+i*21;
  u[0]=b.kg; u[1]=b.cx; u[2]=b.cy; u[3]=b.cz; u[4]=b.yaw; u[5]=b.pitch; u[6]=b.roll; u[7]=b.swing; u[8]=b.hip; u[9]=b.length; u[10]=b.bite; u[11]=b.w; u[12]=b.muscle; u[13]=b.mineral; u[14]=b.pc; u[15]=b.coat; u[16]=b.brain_cost_base; u[17]=b.fmr_lo; u[18]=b.fmr_hi; u[19]=b.F; u[20]=b.bone;
 }
}