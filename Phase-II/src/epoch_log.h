n=born;
        epoch[13]+=n;
        if(n>0){
            double x=0.,h=0.,z=0.,M=0.,at_edge=0.;
            for(int r=0;r<n;r++){
                Body b=next[r];
                x+=b.x;h+=b.h;z+=b.z;M+=exp(b.x);
                at_edge+=b.x<c.lo[0]+.10||b.x>c.hi[0]-.10||
                     b.h<c.lo[1]+.04||b.h>c.hi[1]-.04||b.z<c.lo[2]+.025||b.z>c.hi[2]-.025;
            }
            x/=n;h/=n;z/=n;M/=n;at_edge/=n;
            epoch[0]+=1.;epoch[1]+=n;epoch[2]+=x;epoch[3]+=h;epoch[4]+=z;epoch[5]+=M;
            epoch[6]+=x>0.;epoch[7]+=(z+(1./3.+tab[0])*x)>0.;epoch[8]+=(h+x/3.)>0.;
            epoch[9]+=at_edge;epoch[10]+=x*x;
            epoch[11]=fmin(epoch[11],x);epoch[12]=fmax(epoch[12],x);
            if(epoch[22]==0. && x<-.6931471805599453094)epoch[22]=i+1;
            if(epoch[23]==0. && x>.6931471805599453094)epoch[23]=i+1;
            if(epoch[24]==0. && at_edge>.05)epoch[24]=i+1;
        }
