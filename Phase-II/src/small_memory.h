/* CP1i. A finite controller with five persistent mutable bits, no regime signal.
   A uniform experiment over six offered cues. Response and reference maps can differ. */
INLINE int ones5(int x){
    return (x&1)+((x>>1)&1)+((x>>2)&1)+((x>>3)&1)+((x>>4)&1);
}
INLINE int revise(int mode,int b,int pattern){
    if(mode==0)return 31;
    if(mode==2)return pattern;
    if(mode==3 && b!=31)return (b&pattern)?b:0;
    if(mode==4 && !(b&pattern))return pattern?pattern:31;
    return b&pattern;
}
ENTRY void small_run(const unsigned char *decisions,const unsigned char *prior,const unsigned char *actual,
     const int *code,const R *noise,R *out,int size){
    LOOP(size){
        const int opt=code[5*i],rig=code[5*i+1],mode=code[5*i+2],scenario=code[5*i+3],m=code[5*i+4];
        const R flip=noise[i*2],recast=noise[i*2+1];
        R p[160],v[160];
        for(int k=0;k<160;++k)p[k]=(k%32==31?.2:0.);
        for(int step=0;step<24;++step){
            for(int k=0;k<160;++k)v[k]=0.;
            if(step>0 && (recast>0. || (scenario==1 && step==12))){
                R mix=(scenario==1 && step==12?1.:recast);
                for(int k=0;k<32;++k){
                    R q=0.;
                    for(int j=0;j<5;++j)q+=p[j*32+k];
                    for(int j=0;j<5;++j)p[j*32+k]=(1.-mix)*p[j*32+k]+q*.2*mix;
                }
            }
            if(scenario==2 && step==12){
                for(int k=0;k<64;++k){
                    int z=(4-k/32)*32+k%32;
                    R u=p[k];p[k]=p[z];p[z]=u;
                }
            }
            R reward=0.,sum=0.,alarm=0.,stored=0.;
            for(int k=0;k<160;++k){
                const R mass=p[k];if(mass<=0.)continue;
                const int j=k/32,b=k%32;
                sum+=mass;
                if(b==0)alarm+=mass;
                if(b!=31 && b!=0)stored+=mass;
                for(int c=0;c<6;++c){
                    int a=decisions[(opt*32+b)*6+c],q=(rig*6+c)*m+a;
                    int z=prior[q],yes=(actual[q]>>j)&1;
                    if(yes)reward+=mass/6.;
                    int bit=yes?z:(31^z);
                    v[j*32+revise(mode,b,bit)]+=mass*(1.-flip)/6.;
                    if(flip>0.)v[j*32+revise(mode,b,31^bit)]+=mass*flip/6.;
                }
            }
            R *row=out+(i*24+step)*4;
            row[0]=reward;row[1]=sum;row[2]=alarm;row[3]=stored;
            for(int k=0;k<160;++k)p[k]=v[k];
        }
    }
}
