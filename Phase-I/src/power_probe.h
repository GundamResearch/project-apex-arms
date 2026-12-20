// APEX/GS2017, GPL-3.0. Read-only muscle accounting after each complete integration step.
// Channels are signed. Work is accumulated per actuator before combining different muscles.
#include "MAMuscleComplete.h"
#include <array>
struct ApxPower {
    std::array<double,14> total{};
    std::array<std::array<double,14>,78> individual{};
    std::array<MAMuscleComplete*,78> m{};
    std::array<std::string,78> names;
    FILE *series=nullptr;
    void start(Simulation *s){
        if(s->GetMuscleList()->size()!=78)std::exit(80);
        int j=0;
        for(auto &a:*s->GetMuscleList()){
            auto *v=dynamic_cast<MAMuscleComplete*>(a.second);if(!v)std::exit(81);
            m[j]=v;names[j]=a.first;j++;
        }
        series=std::fopen("powers.f64","wb");if(!series)std::exit(82);
    }
    void add(int j,int k,double delta){total[k]+=delta;individual[j][k]+=delta;}
    void tick(double dt,double t,bool keep){
        for(int j=0;j<78;j++){
            auto *a=m[j];
            const double p=a->GetPower(),ce=a->GetPCE(),se=a->GetPSE(),pe=a->GetPPE();
            add(j,0,p*dt);add(j,p>=0?1:2,p*dt);
            add(j,3,a->GetMetabolicPower()*dt);
            add(j,ce>=0?4:5,ce*dt);add(j,se>=0?6:7,se*dt);add(j,pe>=0?8:9,pe*dt);
            add(j,10,std::abs(ce+se+pe-p)*dt);
            add(j,11,a->GetActivation()*dt);
            add(j,12,std::abs(p)*dt);
            add(j,13,a->GetActivation()*a->GetActivation()*dt);
        }
        if(keep){
            if(std::fwrite(&t,8,1,series)!=1||std::fwrite(total.data(),8,total.size(),series)!=total.size())std::exit(83);
        }
    }
    void end(){
        std::fclose(series);
        std::ofstream o("muscle_work.csv");o.precision(17);
        o<<"muscle,net_J,pos_J,neg_J,metabolic_J,ce_pos_J,ce_neg_J,se_pos_J,se_neg_J,pe_pos_J,pe_neg_J,abs_gap_J,activation_s,gross_J,activation2_s\n";
        for(int j=0;j<78;j++){o<<names[j];for(auto x:individual[j])o<<","<<x;o<<"\n";}
    }
};