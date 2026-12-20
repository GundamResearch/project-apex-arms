// PROJECT APEX, GPL-3.0. No world joint, opposing torques between trunk and thigh.
// q1 is the rotation of body 1 relative to body 2 along the specified trunk axis.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include "Body.h"
#include "UniversalJoint.h"
namespace frontal {
static void fault(const char* msg){std::fprintf(stderr,"frontal: %s\n",msg);std::exit(82);}
static double bound(double x,double r){return std::max(-r,std::min(r,x));}
struct Balance {
 static constexpr int N=512,F=6;
 double c[40],ref[N][2],sens[6]={},hist[128][6]={},old[6]={},goal[2]={},work[2]={},pos[2]={};
 double theta[2]={},rate[2]={},last_tau[2]={},maxTorque=0.,maxRate=0.,maxAbs=0.,maxPower=0.,maxCheck=0.,maxVel=0.,maxAlign=0.,sq=0.;
 double last_rate[2]={},last_q[2]={},sumRule=0.,checkPower=0.,dump[28]={};
 int step=0,every=50,updates=0,delay=0,feedback=0,hit=0,motor=0;
 FILE *rec=nullptr;
 Balance(){
  FILE *fp=std::fopen("frontal.f64","rb");
  if(!fp)return;
  if(std::fread(c,8,40,fp)!=40 || std::fread(ref,8,N*2,fp)!=N*2 || std::fgetc(fp)!=EOF) fault("invalid parameter file");
  std::fclose(fp);
  every=(int)c[38];delay=(int)c[37];feedback=(int)c[36];
  if(c[0]<=0.||c[1]<0.||c[2]<0.||c[3]<=0.||every<1||delay<0||delay>125)fault("bounds");
  rec=std::fopen("frontal_out.f64","wb");if(!rec)fault("trace");
  motor=1;
 }
 ~Balance(){
  if(!motor)return;
  if(rec)std::fclose(rec);
  FILE *fp=std::fopen("frontal.csv","w");if(!fp||!step) fault("empty");
  std::fprintf(fp,"steps,updates,pos_l,pos_r,net_l,net_r,max_Nm,rms_Nm,max_rate,max_q,max_kW,clip_fraction,power_check,axis_error,fd_error,angle_rate_diff,speed_residual\n%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",step,updates,pos[0],pos[1],work[0],work[1],maxTorque,std::sqrt(sq/(2.*step)),maxRate,maxAbs,maxPower/1000.,hit/(2.*step),checkPower,maxAlign,maxCheck,maxVel,sumRule);
  std::fclose(fp);
 }
 void after(double dt,Joint* left,Joint* right){
    if(!motor)return;
    for(int k=0;k<2;k++){
       auto j=dynamic_cast<UniversalJoint*>(k?right:left);
       double dq=j->GetUniversalAngle1()-last_q[k],dw=last_tau[k]*dq,rr=j->GetUniversalAngle1Rate();
       maxCheck=std::max(maxCheck,std::fabs(dq/dt-rr));
       work[k]+=dw;pos[k]+=std::max(0.,dw);sumRule+=std::fabs(dw-last_tau[k]*rr*dt);
    }
 }
 void frame(double t,double dt,Body* body,Joint* left,Joint* right){
   if(!motor)return;
   if(dt<=0.||std::fabs(dt-.0001)>1.e-9)fault("step size");
   double phi=t/c[0];phi-=std::floor(phi);int bin=std::min(N-1,int(phi*N));
   const double *p=body->GetPosition(),*v=body->GetLinearVelocity(),*q=body->GetQuaternion(),*w=body->GetAngularVelocity();
   double sgnroll=2.*(q[0]*q[1]+q[2]*q[3]),yaw=2.*(q[0]*q[3]-q[1]*q[2]);
   if(!(step%20)){
     double raw[F]={sgnroll,w[0],yaw,w[2],p[1]-ref[bin][0],v[1]-ref[bin][1]};
     double a=1.-std::exp(-.002/.024);
     for(int j=0;j<F;j++){
       sens[j]+=a*(raw[j]-sens[j]);
       old[j]=(delay==0?sens[j]:hist[updates%delay][j]);
       if(delay)hist[updates%delay][j]=sens[j];
     }
     for(int k=0;k<2;k++){
       double sig=k?-1.:1.,s=phi+(k?.5:0.)+c[4];s-=std::floor(s);
       // Left foot is in swing approx 0.30--0.79 cycles in the original S4 motion.
       double blend=.5-.5*std::cos(6.283185307179586*(s-.10));
       double target=sig*(c[5]+c[6]*blend+c[7]*std::sin(6.283185307179586*s));
       if(feedback){
         for(int j=0;j<F;j++)target+=(c[8+j]*(1.-blend)+c[14+j]*blend)*old[j];
       }
       goal[k]=bound(target,c[20]);
     }
     updates++;
   }
   for(int k=0;k<2;k++){
     auto j=dynamic_cast<UniversalJoint*>(k?right:left);
     if(!j||j->GetBody1()!=body)fault("joint");
     dVector3 ax,ay;j->GetUniversalAxis1(ax);j->GetUniversalAxis2(ay);
     theta[k]=j->GetUniversalAngle1();rate[k]=j->GetUniversalAngle1Rate();
     if(!std::isfinite(theta[k]+rate[k]))fault("nonfinite");
     const auto v2=j->GetBody2()->GetAngularVelocity();
     double omega=0.,dot=0.;
     for(int a=0;a<3;a++){omega+=ax[a]*(w[a]-v2[a]);dot+=ax[a]*ay[a];}
     maxAlign=std::max(maxAlign,std::fabs(dot));maxVel=std::max(maxVel,std::fabs(omega-rate[k]));
     double cmd=c[1]*(goal[k]-theta[k])-c[2]*rate[k];
     double tau=bound(cmd,c[3]);
     if(std::fabs(cmd)>c[3])hit++;
     double x=ax[0]*tau,y=ax[1]*tau,z=ax[2]*tau;
     dBodyAddTorque(body->GetBodyID(),x,y,z);
     dBodyAddTorque(j->GetBody2()->GetBodyID(),-x,-y,-z);
     checkPower=std::max(checkPower,std::fabs((x*w[0]+y*w[1]+z*w[2])-(x*v2[0]+y*v2[1]+z*v2[2])-tau*rate[k]));
     maxTorque=std::max(maxTorque,std::fabs(tau));maxAbs=std::max(maxAbs,std::fabs(theta[k]));
     maxPower=std::max(maxPower,std::fabs(tau*rate[k]));maxRate=std::max(maxRate,std::fabs(rate[k]));sq+=tau*tau;
     last_tau[k]=tau;last_rate[k]=rate[k];last_q[k]=theta[k];
   }
   if(!(step%every)){
     double data[28]={t,sgnroll,w[0],yaw,w[2],p[1],v[1],p[2],v[2],
       theta[0],rate[0],goal[0],last_tau[0],theta[1],rate[1],goal[1],last_tau[1],
       old[0],old[1],old[2],old[3],old[4],old[5],work[0],work[1],pos[0],pos[1],phi};
     std::fwrite(data,8,28,rec);
   }
   step++;
 }
};
}