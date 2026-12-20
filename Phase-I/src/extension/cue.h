// GPL-3.0. Causal trunk sensing and bounded leg commands, no external forces.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
namespace hip {
static void error(const char* why){std::fprintf(stderr,"posture: %s\n",why);std::exit(46);}
struct Reflex {
    static constexpr int sensors=4,m=78,N=512,lag=25;
    double template_x[N][4],drive[N][m],slope[N][m],which[m],gain[3][4],hip_sign[m],period;
    double history[lag][4]={},temp[4]={},delayed[4]={},u[2][3]={};
    // A smooth programmed command in one-second or shorter blocks, on top of the
    // delayed reflex with the same final per-muscle limit. No state data from the future.
    double cue[40][2][3]={},onset,width;
    double scale=.15,rms=0.,total=0.,absolute=0.,max_effect=0.;
    int step=0,updates=0,channel=0,slot=0,active=0,limited=0;
    bool tick=false,has_gain=false;
    FILE* trace=nullptr;
    static double clip(double x,double r){return std::min(r,std::max(-r,x));}
    Reflex(){
        auto f=std::fopen("posture.f64","rb");if(!f)error("missing input");
        auto load=[f](void *a,size_t n){if(std::fread(a,8,n,f)!=n)error("parameter count");};
        load(&period,1);load(which,m);load(template_x,N*4);load(drive,N*m);load(slope,N*m);load(hip_sign,m);load(gain,12);load(&onset,1);load(&width,1);load(cue,240);
        if(onset<0.||width<.15||width>1.)error("cue clock");
        for(auto &row:cue)for(auto &side:row)for(auto x:side){
            if(std::fabs(x)>1.000001)error("cue bound");
            if(x!=0.)has_gain=true;
        }
        if(std::fgetc(f)!=EOF)error("trailing data");std::fclose(f);
        for(auto &r:gain)for(auto v:r){if(std::fabs(v)>1.000001)error("out of bounds");if(v!=0.)has_gain=true;}
        if(period<1.||period>1.1)error("cycle length");
        trace=std::fopen("sensors.f64","wb");if(!trace)error("trace");
    }
    ~Reflex(){
        if(trace)std::fclose(trace);
        FILE* f=std::fopen("posture.csv","w");if(!f||!active)error("stats");
        std::fprintf(f,"steps,updates,commands,mean_abs,rms,max_delta,limit_share,total_delta\n%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",
            step,updates,active,absolute/active,std::sqrt(rms/active),max_effect,double(limited)/active,total);
        std::fclose(f);
    }
    void frame(double t,double dt,Body* b){
        if(step&&channel!=m)error("count");
        if(!b||std::fabs(dt-.0001)>1e-10)error("sample interval");
        channel=0;tick=(step%20)==0;
        if(!tick)return;
        slot=std::min(N-1,int((t/period-std::floor(t/period))*N));
        auto q=b->GetQuaternion();auto w=b->GetAngularVelocity();
        auto p=b->GetPosition();auto v=b->GetLinearVelocity();
        double *a=template_x[slot];
        double raw[4]={
            (2.*(q[2]*q[3]+q[0]*q[1])+.16*w[0])/.13,
            (2.*(q[0]*q[3]-q[1]*q[2])+.16*w[2])/.10,
            (2.*(q[0]*q[2]-q[3]*q[1])-a[0]+.14*(w[1]-a[1]))/.12,
            (p[2]-a[2]+.13*(v[2]-a[3]))/.22};
        double alpha=1.-std::exp(-.002/.024);
        for(int i=0;i<4;i++){
            temp[i]+=alpha*(clip(raw[i],2.)-temp[i]);
            delayed[i]=history[updates%lag][i];
            history[updates%lag][i]=temp[i];
        }
        for(int j=0;j<3;j++){
            auto k=gain[j];
            double d=k[0]*delayed[0]+k[1]*delayed[1];
            double c=k[2]*delayed[2]+k[3]*delayed[3];
            u[0][j]=scale*clip(c+d,1.);u[1][j]=scale*clip(c-d,1.);
        }
        const double pos=(t-onset)/width;
        if(pos>=0.&&pos<40.){
            const int k=int(pos);
            const double frac=pos-k;
            const double b=std::min(1.,std::min(frac,1.-frac)*6.);
            const double a=.5-.5*std::cos(3.141592653589793*b);
            for(int i=0;i<2;i++)for(int j=0;j<3;j++){
                if(cue[k][i][j]!=0.)u[i][j]=clip(u[i][j]+scale*a*cue[k][i][j],scale);
            }
        }
        std::fwrite(&t,8,1,trace);std::fwrite(raw,8,4,trace);std::fwrite(delayed,8,4,trace);std::fwrite(u,8,6,trace);
        updates++;
    }
    double calc(Muscle* muscle,double stim){
        int j=channel++;if(j>=m)error("count overrun");
        if(j==m-1)step++;
        if(which[j]==0)return stim;
        int side=which[j]>0?0:1;
        double cmd=u[side][0]*drive[slot][j]+u[side][1]*slope[slot][j]+u[side][2]*hip_sign[j];
        double diff=clip(cmd,scale);
        double baseline=std::min(1.,std::max(0.,stim));
        double result=std::min(1.,std::max(0.,baseline+diff));
        double change=result-baseline;
        if(std::fabs(cmd)>scale)limited++;
        active++;rms+=change*change;absolute+=std::fabs(change);total+=change;
        max_effect=std::max(max_effect,std::fabs(change));
        return (!has_gain||diff==0.)?stim:result;
    }
};
}
