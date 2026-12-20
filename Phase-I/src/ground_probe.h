// GPL-3.0 read-only diagnostic for GaitSym/ODE. Executed AFTER a step. Never writes solver data.
#include <map>
#include <cmath>
struct GroundAudit {
    struct Twist { double p[3],v[3],w[3]; };
    std::map<dBodyID,Twist> old;
    Simulation *sim;
    FILE* output=nullptr;
    void remember(){
        for(auto &entry:*sim->GetBodyList()){
            auto *b=entry.second;
            auto &s=old[b->GetBodyID()];
            for(int j=0;j<3;j++){
                s.p[j]=b->GetPosition()[j];
                s.v[j]=b->GetLinearVelocity()[j];
                s.w[j]=b->GetAngularVelocity()[j];
            }
        }
    }
    void start(Simulation *solver){
        sim=solver;
        output=std::fopen("ground.f64","wb");
        if(!output)std::exit(23);
        remember();
    }
    void tick(double step, double t){
        // First six elements: ALL contact forces and moments about the world origin.
        // Next two: gravity moments (third is zero). Values are rates before multiplying by dt.
        double a[24]={};
        for(auto &entry:*sim->GetBodyList()){
            auto *b=entry.second;
            auto &s=old.at(b->GetBodyID());
            double mg=b->GetMass()*9.81;
            a[6]-=mg*s.p[1];a[7]+=mg*s.p[0];
        }
        for(auto &i:*sim->GetGeomList()){
            bool foot=i.first.find("Foot")!=std::string::npos;
            auto *sensor=i.second;
            if(!sensor->GetBody())continue;
            for(auto *c:*sensor->GetContactList()){
                auto *data=c->GetJointFeedback();
                auto id=sensor->GetBody();
                int ordering=(dJointGetBody(c->GetJointID(),0)==id)?0:1;
                if(dJointGetBody(c->GetJointID(),1-ordering)!=nullptr)std::exit(29);
                auto f=ordering?data->f2:data->f1;
                auto p=*c->GetContactPosition();
                auto &s=old.at(id);
                for(int j=0;j<3;j++) {
                    int x=(j+1)%3,y=(j+2)%3;
                    a[j]+=f[j];a[3+j]+=p[x]*f[y]-p[y]*f[x];
                }
                if(!foot){a[22]+=std::abs(f[2]);continue;}
                auto w=dBodyGetAngularVel(id);auto v=dBodyGetLinearVel(id);
                double u0[3],u1[3];
                for(int j=0;j<3;j++){
                    int x=(j+1)%3,y=(j+2)%3;
                    u0[j]=s.v[j]+s.w[x]*(p[y]-s.p[y])-s.w[y]*(p[x]-s.p[x]);
                    u1[j]=v[j]+w[x]*(p[y]-s.p[y])-w[y]*(p[x]-s.p[x]);
                }
                double pre=f[0]*u0[0]+f[1]*u0[1],post=f[0]*u1[0]+f[1]*u1[1];
                double central=0.5*(pre+post);
                a[8]+=pre;a[9]+=post;a[10]+=std::max(0.,central);a[11]+=std::min(0.,central);
                a[12]+=0.5*f[2]*(u0[2]+u1[2]);
                a[13]+=std::min(0.,f[2]);
                double z=std::max(0.,f[2]);
                a[14]+=z;
                if(std::hypot(f[0],f[1])>.85*f[2]+1.e-3)a[15]+=z;
                double b0=std::hypot(u0[0],u0[1]),b1=std::hypot(u1[0],u1[1]);
                a[16]+=z*b0;a[17]+=z*b1;
                if(b0>.2)a[18]+=z;
                if(b1>.2)a[19]+=z;
                if(i.first[0]=='L')a[20]+=z;else a[21]+=z;
                a[23]+=1.;
            }
        }
        std::fwrite(a,8,24,output);
        remember();
    }
    void end(){if(output)std::fclose(output);}
};