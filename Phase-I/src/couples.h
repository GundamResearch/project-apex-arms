// GPL-3.0. Optional moment conservation for passive, massless paths.
// This CLI simulates one individual with a single solver thread.
#include <cmath>
#include <cstdio>
#include <vector>
#include <map>
#include <string>
#include <cstdlib>
double apex_link[6]={}; int apex_link_mode=0;
namespace apex_moment {
struct Vec {
    double x,y,z;
    Vec():x(0),y(0),z(0){}
    Vec(double a,double b,double c):x(a),y(b),z(c){}
    explicit Vec(const double* p):x(p[0]),y(p[1]),z(p[2]){}
    Vec operator+(Vec q)const{return {x+q.x,y+q.y,z+q.z};}
    Vec operator-(Vec q)const{return {x-q.x,y-q.y,z-q.z};}
    Vec operator*(double d)const{return {x*d,y*d,z*d};}
    double dot(Vec q)const{return x*q.x+y*q.y+z*q.z;}
    double size()const{return std::sqrt(dot(*this));}
    Vec cross(Vec q)const{return {y*q.z-z*q.y,z*q.x-x*q.z,x*q.y-y*q.x};}
};
struct Score {
    long long n=0,active=0,both=0;
    int kind=0;
    double dtSum=0,net2=0,fmax=0,tmax=0,after=0,w=0,plus=0,minus=0,peak_added=0;
    Vec impulse;
};
struct Closure {
    bool passive=false;
    std::map<std::string,Score> rows;
    double maxF=0.,maxResidual=0.,maxCorrection=0.,sumW=0.,linkGap=0.;
    Closure(){
        auto p=std::fopen("passive.flag","rb");
        if(p){passive=true;std::fclose(p);}
    }
    ~Closure(){
        FILE *p=std::fopen("couples.csv","w");
        if(!p)return;
        std::fprintf(p,"muscle,type,n,loaded,dual,force_max,torque_max,torque_rms,moment_residual,ix,iy,iz,applied_J,pos_J,neg_J,added_max\n");
        for(auto &kv:rows){
            auto &v=kv.second;
            std::fprintf(p,"%s,%d,%lld,%lld,%lld,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                kv.first.c_str(),v.kind,v.n,v.active,v.both,v.fmax,v.tmax,std::sqrt(v.net2/v.n),v.after,
                v.impulse.x,v.impulse.y,v.impulse.z,v.w,v.plus,v.minus,v.peak_added);
        }
        std::fclose(p);
        p=std::fopen("wrench_summary.csv","w");
        if(!p)return;
        std::fprintf(p,"passive,muscles,Fmax,error_Nm,added_Nm,correction_J,link_error_Nm\n%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",
            int(passive),int(rows.size()),maxF,maxResidual,maxCorrection,sumW,linkGap);
        std::fclose(p);
    }
    void apply(const std::string &name,Muscle* muscle,std::vector<PointForce*> &points,size_t count,double tension,double dt){
        auto &stats=rows[name];
        if(stats.n==0){
            if(dynamic_cast<CylinderWrapStrap*>(muscle->GetStrap()))stats.kind=1;
            else if(dynamic_cast<TwoCylinderWrapStrap*>(muscle->GetStrap()))stats.kind=2;
            else stats.kind=0;
        }
        stats.n++;stats.dtSum+=dt;
        Vec f,net;
        // Local origin for moments avoids subtracting large inertial-frame terms.
        Vec ref(points[0]->point);
        for(size_t i=0;i<count;i++){
            Vec force=Vec(points[i]->vector)*tension;
            f=f+force;
            net=net+(Vec(points[i]->point)-ref).cross(force);
        }
        double force=f.size(),before=net.size();
        stats.net2+=before*before;
        stats.tmax=std::max(stats.tmax,before);
        stats.fmax=std::max(stats.fmax,force);
        stats.impulse=stats.impulse+net*dt;
        maxF=std::max(maxF,force);
        if(tension>0)stats.active++;
        Vec residual=net;
        auto add=[&](size_t index,Vec moment){
            residual=residual+moment; // hypothetical balance is measured also in the bypass tests
            double sz=moment.size();
            if(passive || !(sz>0.))return;
            Body *bone=points.at(index)->body;
            double work=moment.dot(Vec(bone->GetAngularVelocity()))*dt;
            sumW+=work;stats.w+=work;stats.plus+=std::max(work,0.);stats.minus+=std::min(work,0.);
            maxCorrection=std::max(maxCorrection,sz);stats.peak_added=std::max(stats.peak_added,sz);
            dBodyAddTorque(bone->GetBodyID(),moment.x,moment.y,moment.z);
        };
        if(stats.kind==1 && count==3 && Vec(points[2]->vector).size()>0.)add(2,net*(-1.));
        if(stats.kind==2 && count==4){
            if(apex_link_mode==1){
                stats.both++;
                Vec O(points[0]->point),I(points[1]->point),C(points[2]->point),D(points[3]->point);
                Vec F(apex_link),G(apex_link+3);
                Vec a=Vec(points[0]->vector)*tension,b=Vec(points[1]->vector)*tension;
                Vec T=a+Vec(points[2]->vector)*tension;
                linkGap=std::max(linkGap,(F-G).cross(T).size());
                add(2,(F-C).cross(T)-(O-C).cross(a));
                add(3,(D-G).cross(T)-(I-D).cross(b));
            }
            if(apex_link_mode==2)add(2,net*(-1.));
            if(apex_link_mode==3)add(3,net*(-1.));
        }
        maxResidual=std::max(maxResidual,residual.size());
        stats.after=std::max(stats.after,residual.size());
    }
};
}
