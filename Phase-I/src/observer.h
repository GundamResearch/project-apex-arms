// APEX instrument for GaitSym_2017. Read-only observers plus an optional pre-run muscle-length probe.
// Generated builds and this header are distributed with the upstream GPL-3.0 source.
#include "FixedJoint.h"
#include "Contact.h"
#include <cmath>
struct ApexObserver {
    Simulation *S;
    std::vector<Body*> bodies;
    std::vector<FixedJoint*> shafts;
    std::vector<Geom*> sensors;
    std::vector<int> foot;
    double peak[6]={0}, maxraw[6]={0}, peakTime[6]={0};
    double x0=0, minz=1e9,maxz=-1e9,maxAbsY=0,vmin=1e9,pitch=0, flight=0, lapsed=0, longFlight=0;
    double maxPower=0,maxContact=0,impulse[3]={0},mass=0;
    bool bad=false;
    FILE* trajectory=nullptr;
    Body *trunk;
    int skip=50;
    bool init(Simulation* p) {
        S=p;
        if(std::ifstream("probe.flag").good()){
            std::ofstream q("lengths.csv");q.precision(17);
            q<<"name,length_m\n";
            for(auto &a:*S->GetMuscleList())q<<a.first<<","<<a.second->GetLength()<<"\n";
            return true;
        }
        std::ifstream mode("trace.flag");
        bool detailed=mode.good();
        if(detailed){mode>>skip; if(skip<1) skip=50;}
        trunk=S->GetBody("Trunk"); x0=trunk->GetPosition()[0];
        std::ofstream schema("layout.txt");
        for(auto &i:*S->GetBodyList()) {bodies.push_back(i.second);schema<<"body "<<i.first<<"\n";mass+=i.second->GetMass();}
        for(auto &i:*S->GetJointList()) {
            auto* j=dynamic_cast<FixedJoint*>(i.second);
            if(j){shafts.push_back(j);schema<<"shaft "<<i.first<<"\n";}
        }
        if(shafts.size()!=6){std::cerr<<"Expected six section joints\n"; std::exit(11);}
        for(auto &i:*S->GetGeomList()){
            if(i.first.find("Foot")==std::string::npos)continue;
            sensors.push_back(i.second);foot.push_back(i.first[0]=='L'?0:1);
        }
        if(detailed)trajectory=std::fopen("motion.f64","wb");
        return false;
    }
    void frame(){
        double t=S->GetTime(), dt=S->GetTimeIncrement();
        auto p=trunk->GetPosition();auto q=trunk->GetQuaternion();
        minz=std::min(minz,p[2]);maxz=std::max(maxz,p[2]);maxAbsY=std::max(maxAbsY,std::abs(p[1]));
        vmin=std::min(vmin,trunk->GetLinearVelocity()[0]);
        pitch=std::max(pitch,std::abs(2.*(q[0]*q[2]-q[3]*q[1])));
        bad=bad||!std::isfinite(p[2])||!std::isfinite(p[0]);
        double ext[10]={0};
        for(size_t i=0;i<sensors.size();i++){
            for(auto* c:*sensors[i]->GetContactList()){
                auto fb=c->GetJointFeedback();
                auto force=(dJointGetBody(c->GetJointID(),0)==sensors[i]->GetBody())?fb->f1:fb->f2;
                for(int k=0;k<3;k++){ext[foot[i]*5+k]+=force[k];impulse[k]+=force[k]*dt;}
                auto pt=*c->GetContactPosition();
                ext[foot[i]*5+3]+=force[2]*pt[0];ext[foot[i]*5+4]+=force[2]*pt[1];
            }
        }
        double fz=ext[2]+ext[7];
        maxContact=std::max(maxContact,fz/(mass*9.81));
        if(fz<100){flight+=dt;lapsed+=dt;longFlight=std::max(lapsed,longFlight);}else lapsed=0;
        double sigma[6];
        for(int i=0;i<6;i++){
            auto* f=shafts[i];sigma[i]=std::max(std::abs(f->GetLowPassMaxStress()),std::abs(f->GetLowPassMinStress()))*1e-6;
            if(sigma[i]>peak[i]){peak[i]=sigma[i];peakTime[i]=t;}
            maxraw[i]=std::max(maxraw[i],std::max(std::abs(f->GetMaxStress()),std::abs(f->GetMinStress()))*1e-6);
            bad=bad||!std::isfinite(sigma[i]);
        }
        if(trajectory&&(S->GetStepCount()-1)%skip==0){
            std::fwrite(&t,8,1,trajectory);
            for(auto* b:bodies){
                std::fwrite(b->GetPosition(),8,3,trajectory);
                std::fwrite(b->GetQuaternion(),8,4,trajectory);
                std::fwrite(b->GetLinearVelocity(),8,3,trajectory);
                std::fwrite(b->GetAngularVelocity(),8,3,trajectory);
            }
            std::fwrite(sigma,8,6,trajectory);
            std::fwrite(ext,8,10,trajectory);
            double E[]={S->GetMechanicalEnergy(),S->GetMetabolicEnergy()};
            std::fwrite(E,8,2,trajectory);
        }
    }
    void finish(){
        if(trajectory)std::fclose(trajectory);
        std::ofstream out("summary.csv");
        out.precision(17);
        out<<"time_s,steps,mass_kg,travel_m,mean_mps,min_z,max_z,max_abs_y,min_vx,max_sin_pitch,flight_s,longest_flight_s,mechanical_J,metabolic_J,peak_N_BW,impulse_x,impulse_y,impulse_z,invalid";
        for(int i=0;i<6;i++)out<<",peak"<<i<<",time"<<i<<",raw"<<i;
        double dist=trunk->GetPosition()[0]-x0;
        out<<"\n"<<S->GetTime()<<","<<S->GetStepCount()<<","<<mass<<","<<dist<<","<<dist/S->GetTime()<<","<<minz<<","<<maxz<<","<<maxAbsY<<","<<vmin<<","<<pitch<<","<<flight<<","<<longFlight<<","<<S->GetMechanicalEnergy()<<","<<S->GetMetabolicEnergy()<<","<<maxContact<<","<<impulse[0]<<","<<impulse[1]<<","<<impulse[2]<<","<<bad;
        for(int i=0;i<6;i++)out<<","<<peak[i]<<","<<peakTime[i]<<","<<maxraw[i];
        out<<"\n";
    }
};