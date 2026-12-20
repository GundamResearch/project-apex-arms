// APEX voluntary drive + bounded delayed path-length feedback. GPL-3.0.
// Delayed sample-based controller. No state writes other than stimulus to SetActivation.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
namespace apx_feedback {
static void error(const char *why) { std::fprintf(stderr,"feedback: %s\n",why);std::exit(37); }
struct Reflex {
    static constexpr int m=78, bins=512,maxlag=128;
    double ref[bins][m],weight[m],lzero[m],last[m],smoothed[m],queue[maxlag][m],origin[m];
    double kp=0.,kd=0.,delay=.05,tc=.024,limit=.1,period=0.;
    double sum=0.,ssq=0.,peak=0.;long long n=0,clamped=0;
    bool record=false,enabled=false,tick=false;
    int step=0,lag=0,slot=0,channel=0,ns=0;
    double alpha=0.,mix=0.;
    FILE* history=nullptr;FILE* layout=nullptr;
    Reflex(){
        FILE *p=std::fopen("measure_lengths.flag","rb");
        if(p){
           std::fclose(p);record=true;history=std::fopen("lengths_history.f64","wb");layout=std::fopen("names.txt","w");
           if(!history||!layout)error("capture stream");return;
        }
        p=std::fopen("feedback.f64","rb");
        if(!p)return;
        double params[6];
        if(std::fread(params,sizeof(double),6,p)!=6 || std::fread(weight,sizeof(double),m,p)!=m ||
           std::fread(ref,sizeof(double),bins*m,p)!=bins*m)error("target");
        std::fclose(p);
        period=params[0];kp=params[1];kd=params[2];delay=params[3];tc=params[4];limit=params[5];
        if(period<.5||period>2.||delay<.02||delay>.2||tc<.005||tc>.10||limit>.15||limit<0.)error("range");
        enabled=true;
    }
    ~Reflex(){
        if(history)std::fclose(history);
        if(layout)std::fclose(layout);
        if(!enabled||!n)return;
        auto f=std::fopen("control.csv","w");
        if(!f)error("control.csv");
        std::fprintf(f,"stimuli,mean_abs_delta,rms_delta,max_abs_delta,cap_fraction,lag_updates,updates\n");
        std::fprintf(f,"%lld,%.17g,%.17g,%.17g,%.17g,%d,%d\n",n,sum/n,std::sqrt(ssq/n),peak,double(clamped)/n,lag,ns);
        std::fclose(f);
    }
    void frame(double t, double dt){
        if(!enabled && !record)return;
        if(step>0 && channel!=m)error("unexpected count");
        channel=0;
        if(record){std::fwrite(&t,sizeof(double),1,history);return;}
        if(!step){
            if(std::fabs(dt-.0001)>1.e-11)error("requires 10000 Hz");
            lag=int(std::lround(delay/.002));
            if(lag<1||lag>=maxlag)error("delay");
            alpha=1.-std::exp(-.002/tc);
        }
        tick=(step%20)==0;
        if(tick){
            double pos=t/period;pos=(pos-std::floor(pos))*bins;
            slot=std::min(bins-1,int(pos));mix=pos-slot;
            ns++;
        }
    }
    double calc(Muscle* muscle,double stim){
        if(!enabled && !record)return stim;
        const int i=channel++;
        if(i>=m)error("count");
        if(record){
            if(!step)std::fprintf(layout,"%s\n",muscle->GetName()->c_str());
            double z=muscle->GetLength();std::fwrite(&z,sizeof(double),1,history);
            if(i==m-1)step++;return stim;
        }
        if(tick){
            const double z=muscle->GetLength();
            if(!step){lzero[i]=z;if(z<1.e-6)error("initial length");}
            const double target=ref[slot][i]+mix*(ref[(slot+1)%bins][i]-ref[slot][i]);
            double deviation=z/lzero[i]-target;
            // Low pass and its causal derivative; command applied after a delay.
            const double change=alpha*(deviation-smoothed[i]);
            smoothed[i]+=change;
            const double u=weight[i]*(kp*smoothed[i]+kd*change/.002);
            last[i]=queue[(ns-1)%lag][i];
            queue[(ns-1)%lag][i]=std::max(-limit,std::min(limit,u));
        }
        if(i==m-1)step++;
        if(weight[i]==0)return stim;
        double base=std::max(0.,std::min(1.,stim)),v=std::max(0.,std::min(1.,base+last[i]));
        double d=std::fabs(v-base);n++;sum+=d;ssq+=d*d;peak=std::max(peak,d);
        if(std::fabs(last[i])>=limit-1.e-12)clamped++;
        return v;
    }
};
}