// GPL-3.0. Inserted into apx_iso::System for diagnostic builds only.
    bool repair_flag=false;
    void repair(){
        const double original=error();
        int route=-1;
        if(std::getenv("APEX_RETRY_ON")){
            double save[MAXK],best[MAXK],coeff[MAXK];
            double champion=original;
            for(int j=0;j<k;j++){save[j]=best[j]=x[j];coeff[j]=hi[j];}
            // Warm start by continuation in tangential radius. The accepted root
            // always uses the original coefficient and residual tolerance.
            const int levels[6]={1,4,16,64,256,512};
            const double damp[6]={.57,.90,.52,.74,.91,.36};
            for(int phase=0;phase<6 && champion>eps;phase++){
                for(int j=0;j<k;j++)x[j]=(phase?0.:save[j]);
                int m=levels[phase];
                for(int stage=phase?0:1;stage<=m;stage++){
                    for(int j=0;j<k;j++)if(normal[j]>=0) hi[j]=stage==m?coeff[j]:coeff[j]*(double(stage)/m);
                    relax(10,damp[phase]);pgs+=10;
                    for(int it=0;it<(stage==m?512:48);it++){
                        double loss=projection(x,true);
                        if(error()<=eps)break;
                        bool moved=false;
                        if(linear()){
                            for(double scale=1.;scale>=.000001;scale*=.5){
                                for(int j=0;j<k;j++)trial[j]=x[j]+scale*step[j];
                                if(projection(trial,false)<loss*(1.-1.e-6*scale)){
                                    std::memcpy(x,trial,k*sizeof(double));moved=true;break;
                                }
                            }
                        }
                        ++iterations;
                        if(!moved || ((it+1)%32==0)){
                            int n=stage==m?128:16;relax(n,damp[phase]);pgs+=n;
                        }
                    }
                }
                projection(x,false);
                if(error()<champion){
                    route=phase;champion=error();
                    for(int j=0;j<k;j++)best[j]=x[j];
                }
            }
            for(int j=0;j<k;j++){hi[j]=coeff[j];x[j]=best[j];}
            projection(x,false);
        }
        FILE* fp=std::fopen("exception.dat","a");
        if(!fp)fail("exception record");
        std::fprintf(fp,"%llu %d %d %.17g %.17g %d\n",calls,n,k,original,error(),route);
        std::fclose(fp);
    }
