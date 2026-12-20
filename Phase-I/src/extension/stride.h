// PROJECT APEX. GPL-3.0. Nominal hinge-angle playback as a target for internal torque pairs only.
// The target has no world reaction forces. The same XML muscles remain active.
#pragma once
#include "HingeJoint.h"
#include "Body.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
namespace apex_drive {
inline void die(const char* msg){std::fprintf(stderr,"joint driver: %s\n",msg);std::exit(74);}
class Tracker {
    using J=HingeJoint;
    J* joint[8]={};
    // left H,K,A,T followed by right H,K,A,T.
    double x[48]={},q[8]={},rate[8]={},tau[8]={},sumPos[8]={},sumW[8]={},maxPos[8]={},maxTau[8]={},rms[8]={};
    double filter[8]={},delayed[8]={},history[128][8]={},e[8]={};
    double error=0.,maxfd=0.,diff=0.,maxdel=0.,rateCheck=0.,root=0.,anglegap=0.;
    int step=0,updates=0,hit[8]={},length=0,lat=0;
    bool active=false,record=false;
    FILE* io=nullptr;
    std::vector<double> ref;
    static double clip(double f,double c){return std::max(-c,std::min(c,f));}
    void inspect(Body* b,double* row){
       auto p=b->GetPosition(),v=b->GetLinearVelocity(),w=b->GetAngularVelocity(),Q=b->GetQuaternion();
       for(int i=0;i<8;i++){
          q[i]=joint[i]->GetHingeAngle();rate[i]=joint[i]->GetHingeAngleRate();
          row[i]=q[i];row[i+8]=rate[i];
       }
       row[16]=2*(Q[0]*Q[2]-Q[1]*Q[3]);row[17]=w[1];row[18]=p[2];row[19]=v[2];row[20]=v[0];
       row[21]=p[1];row[22]=v[1];row[23]=2*(Q[0]*Q[1]+Q[2]*Q[3]);row[24]=w[0];row[25]=2*(Q[0]*Q[3]-Q[1]*Q[2]);row[26]=w[2];row[27]=p[0];
    }
 public:
    Tracker(){
       FILE *fp=std::fopen("follow.f64","rb");
       if(!fp)return;
       if(std::fread(x,8,48,fp)!=48)die("parameters");
       active=true;length=(int)x[0];lat=(int)x[1];record=length==0;
       if(!record){
           if(length<100||length>110000||lat<0||lat>100)die("invalid horizon or delay");
           ref.resize(28*length);
           if(std::fread(ref.data(),8,ref.size(),fp)!=ref.size())die("invalid trajectory");
       }
       if(std::fgetc(fp)!=EOF)die("extra data");
       std::fclose(fp);
       io=std::fopen("follow_out.f64","wb");if(!io)die("log");
    }
    ~Tracker(){
       if(!active)return;
       std::fclose(io);
       FILE* fp=std::fopen("follow.csv","w");
       if(!step||!fp)die("step accounting");
       std::fprintf(fp,"joint,steps,net_J,pos_J,peak_Nm,rms_Nm,max_power_W,clip_fraction,max_angle_increment_error,kinematic_L1_J,net_pair_power_error,rate_error,angle_tracking_max\n");
       for(int i=0;i<8;i++)
        std::fprintf(fp,"%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",i,step,sumW[i],sumPos[i],maxTau[i],std::sqrt(rms[i]/step),maxPos[i],hit[i]/double(step),maxfd,diff,error,rateCheck,anglegap);
       std::fclose(fp);
    }
    template<class M>void frame(double t,double dt,Body* b,M& joints){
       if(!active)return;
       if(step==0){
         const char* names[8]={"LeftHipJoint","LeftKneeJoint","LeftAnkleJoint","LeftMTPJoint","RightHipJoint","RightKneeJoint","RightAnkleJoint","RightMTPJoint"};
         for(int i=0;i<8;i++){joint[i]=dynamic_cast<J*>(joints.at(names[i]));if(!joint[i])die("needs original hinge");}
       }
       double row[28];inspect(b,row);
       if(record){std::fwrite(row,8,28,io);return;}
       const double *z=&ref[28*std::min(length-1,step)];
       double phi=t/x[2];phi-=std::floor(phi);
       if(step%20==0){
          double drift[8]={row[16]-z[16],row[17]-z[17],row[18]-z[18],row[19]-z[19],row[20]-z[20],row[23]+.15*row[24],row[25]+.15*row[26],row[21]+.25*(row[22]-z[22])};
          double alpha=1.-std::exp(-.002/.024);
          for(int j=0;j<8;j++){
             filter[j]+=alpha*(drift[j]-filter[j]);
             if(lat){delayed[j]=history[updates%lat][j];history[updates%lat][j]=filter[j];}
             else delayed[j]=filter[j];
          }
          updates++;
       }
       for(int k=0;k<8;k++){
          int j=k%4;
          double side=(k<4)?1.:-1.;
          double phase=phi+(k<4?0.:.5);
          double stance=.5+.5*std::cos(6.283185307179586*(phase-.065+x[47]));
          double err=clip(z[k]-q[k],.5);anglegap=std::max(anglegap,std::fabs(err));
          // Units on x[4:16] are kNm, with radians and seconds. Other terms are similarly scaled.
          double value=x[4+j]*err+x[8+j]*(z[k+8]-rate[k]);
          double sy=(k<4)?-1.:1.;
          dVector3 ax;joint[k]->GetHingeAxis(ax);
          sy=ax[1];
          if(j==0){
             double pitch=-x[16]*delayed[0]-x[17]*delayed[1]-x[18]*delayed[4];
             double roll=x[19]*delayed[5]+x[20]*delayed[6]+x[21]*delayed[7];
             value+=sy*(pitch+side*roll)*(1.+x[22]*(2.*stance-1.));
          }
          double collect=x[23+j]*delayed[0]+x[27+j]*delayed[1]+x[31+j]*delayed[2]+x[35+j]*delayed[3];
          double cross=side*(x[39+j]*delayed[5]+x[43+j]*delayed[6]);
          value+=sy*(collect+cross)*stance;
          tau[k]=1000.*clip(value,x[12+j]);
          if(std::fabs(value)>x[12+j])hit[k]++;
          const double a=ax[0]*tau[k],y=ax[1]*tau[k],c=ax[2]*tau[k];
          auto b1=joint[k]->GetBody1(),b2=joint[k]->GetBody2();
          auto u=b1->GetAngularVelocity(),v=b2->GetAngularVelocity();
          double speed=ax[0]*(u[0]-v[0])+ax[1]*(u[1]-v[1])+ax[2]*(u[2]-v[2]);
          rateCheck=std::max(rateCheck,std::fabs(speed-rate[k]));
          error=std::max(error,std::fabs(a*u[0]+y*u[1]+c*u[2]-a*v[0]-y*v[1]-c*v[2]-tau[k]*rate[k]));
          maxTau[k]=std::max(maxTau[k],std::fabs(tau[k]));rms[k]+=tau[k]*tau[k];
          maxPos[k]=std::max(maxPos[k],std::fabs(tau[k]*rate[k]));
          if(tau[k]){
             dBodyAddTorque(b1->GetBodyID(),a,y,c);
             dBodyAddTorque(b2->GetBodyID(),-a,-y,-c);
          }
       }
       if(step%50==0){
          std::fwrite(row,8,28,io);std::fwrite(tau,8,8,io);std::fwrite(delayed,8,8,io);
       }
    }
    void after(double dt){
       if(!active)return;
       if(!record)for(int j=0;j<8;j++){
          const double a=joint[j]->GetHingeAngle()-q[j],v=joint[j]->GetHingeAngleRate();
          double dq=std::atan2(std::sin(a),std::cos(a)),work=dq*tau[j];
          sumW[j]+=work;sumPos[j]+=std::max(work,0.);
          maxfd=std::max(maxfd,std::fabs(dq/dt-v));diff+=std::fabs(work-tau[j]*v*dt);
       }
       step++;
    }
};
}