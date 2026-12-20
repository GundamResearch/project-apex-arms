// Probe only. Replay recorded poses, evaluate upstream straps, and intersect six
// material planes. Never takes a dynamics step. GPL-3.0, as the upstream code.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
int probe_count=0,probe_wrap=0;
double probe_xyz[256][3];
static double pdist(const double* a,const double* b) {
    double sum=0;
    for (int i=0;i<3;i++) sum+=(a[i]-b[i])*(a[i]-b[i]);
    return std::sqrt(sum);
}
static double pdot(const double* a,const double* b,const double* ref) {
    return a[0]*(b[0]-ref[0])+a[1]*(b[1]-ref[1])+a[2]*(b[2]-ref[2]);
}
static int route_probe(Simulation *S) {
    auto in=fopen("samples.f64","rb");
    if (!in) return -1;
    constexpr int bodyCount=21, sections=6, paths=78, markers=18;
    double row[bodyCount*7+sections*12],lengths[256];
    int frame=0;
    FILE *hit=fopen("intersections.f64","wb"),*check=fopen("lengths.f64","wb"),*poly=nullptr;
    if(std::ifstream("polylines.flag").good())poly=fopen("polylines.f32","wb");
    if(!hit || !check || S->GetMuscleList()->size()!=paths || S->GetBodyList()->size()!=bodyCount)return 5;
    std::ofstream schema("probe.txt");
    for(auto &i:*S->GetBodyList())schema<<"body "<<i.first<<"\n";
    for(auto &i:*S->GetMuscleList())schema<<"path "<<i.first<<"\n";
    while (std::fread(row,sizeof(row),1,in)==1) {
        int k=0;
        for(auto &i:*S->GetBodyList()){
            const double *p=row+7*k++;
            i.second->SetPosition(p[0],p[1],p[2]);
            i.second->SetQuaternion(p[3],p[4],p[5],p[6]);
        }
        int path=0;
        for(auto &i:*S->GetMuscleList()){
            probe_count=0;probe_wrap=-10;
            i.second->CalculateStrap(0.);
            auto& pts=*(i.second->GetPointForceList());
            if(probe_wrap==-10){
                probe_count=pts.size();
                for(int b=0;b<probe_count;b++){
                    int j=b==0?0:(b==probe_count-1?1:b+1);
                    for(int c=0;c<3;c++)probe_xyz[b][c]=pts[j]->point[c];
                }
            }
            if(probe_count<2||probe_count>254 || (probe_wrap<0 && probe_wrap!=-10)){
                fprintf(stderr,"route failed %d %d %d %s\n",frame,path,probe_count,i.first.c_str());
                return 8;
            }
            lengths[0]=0.;
            for (int a=1;a<probe_count;a++)lengths[a]=lengths[a-1]+pdist(probe_xyz[a-1],probe_xyz[a]);
            const double L=lengths[probe_count-1];
            if(!std::isfinite(L)||L<.015) return 9;
            const double audit[]={i.second->GetLength(),L,pdist(probe_xyz[0],pts[0]->point),pdist(probe_xyz[probe_count-1],pts[1]->point),double(probe_wrap),double(probe_count)};
            fwrite(audit,sizeof(double),6,check);
            if(poly && frame%4==0){
                // Display-only samples. Collision calculations below retain every arc chord.
                float p[markers][3];int idx=1;
                for(int a=0;a<markers;a++){
                    double t=L*a/(markers-1);
                    while(idx<probe_count-1 && lengths[idx]<t)idx++;
                    double f=(t-lengths[idx-1])/std::max(1e-14,lengths[idx]-lengths[idx-1]);
                    for(int j=0;j<3;j++)p[a][j]=float(probe_xyz[idx-1][j]+f*(probe_xyz[idx][j]-probe_xyz[idx-1][j]));
                }
                fwrite(p,sizeof(p),1,poly);
            }
            for(int k=0;k<sections;k++){
                const double *orig=row+7*bodyCount+k*12;
                const double *U=orig+3,*V=orig+6,*N=orig+9;
                double pz=pdot(N,probe_xyz[0],orig);
                for (int a=1;a<probe_count;a++){
                    double qz=pdot(N,probe_xyz[a],orig);
                    if((pz<0)!=(qz<0)){
                        const double f=pz/(pz-qz);
                        double P[3];for(int j=0;j<3;j++)P[j]=probe_xyz[a-1][j]*(1.-f)+probe_xyz[a][j]*f;
                        double s=lengths[a-1]*(1.-f)+lengths[a]*f;
                        double record[]={double(frame),double(path),double(k),pdot(U,P,orig),pdot(V,P,orig),s,L-s,pdot(N,P,orig)};
                        fwrite(record,sizeof(double),8,hit);
                    }
                    pz=qz;
                }
            }
            path++;
        }
        frame++;
    }
    fclose(in);fclose(hit);fclose(check);if(poly)fclose(poly);
    fprintf(stdout,"probed %d poses, 78 paths, 6 sections\n",frame);
    return 0;
}
