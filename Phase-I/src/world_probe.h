// GPL-3.0. Optional 26-column supplement to ground_probe.h.
extern double apx_applied[6];
#include "ground_probe.h"
struct WorldAudit : GroundAudit {
    FILE* auxiliary=nullptr;
    void start(Simulation *s) {
        GroundAudit::start(s);
        auxiliary=std::fopen("world.f64","wb");if(!auxiliary)std::exit(24);
    }
    void tick(double step,double t) {
        double a[26]={};
        for(int j=0;j<6;j++)a[6+j]=apx_applied[j];
        for (auto &i:*sim->GetJointList()) {
            auto *joint=i.second;
            auto *fb=joint->GetFeedback();
            if(i.first=="TrunkFloatingHinge") {
                Body *b=joint->GetBody1();
                auto &s=old.at(b->GetBodyID());
                if(joint->GetBody2()!=nullptr)std::exit(25);
                for(int j=0;j<3;j++) {
                    int x=(j+1)%3,y=(j+2)%3;
                    a[j]+=fb->f1[j];
                    a[3+j]+=fb->t1[j]+s.p[x]*fb->f1[y]-s.p[y]*fb->f1[x];
                    a[18]+=fb->t1[j]*(s.w[j]+b->GetAngularVelocity()[j])*.5;
                }
                a[19]+=1;
            } else {
                for(int side=0;side<2;side++) {
                    Body* b=side?joint->GetBody2():joint->GetBody1();
                    auto &s=old.at(b->GetBodyID());
                    auto f=side?fb->f2:fb->f1;
                    auto m=side?fb->t2:fb->t1;
                    for(int j=0;j<3;j++) {
                        int x=(j+1)%3,y=(j+2)%3;
                        a[12+j]+=f[j];
                        a[15+j]+=m[j]+s.p[x]*f[y]-s.p[y]*f[x];
                    }
                }
            }
        }
        for(auto &i:*sim->GetGeomList()){
            if(i.first!="HeadContact" && i.first!="TailContact")continue;
            auto* sensor=i.second;
            for(auto* c:*sensor->GetContactList()){
                auto* fb=c->GetJointFeedback();
                auto* f=dJointGetBody(c->GetJointID(),0)==sensor->GetBody()?fb->f1:fb->f2;
                int offset=(i.first=="HeadContact")?20:23;
                for(int j=0;j<3;j++)a[offset+j]+=f[j];
            }
        }
        std::fwrite(a,8,26,auxiliary);
        GroundAudit::tick(step,t);
    }
    void end(){if(auxiliary)std::fclose(auxiliary);GroundAudit::end();}
};