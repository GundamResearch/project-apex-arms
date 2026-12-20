static inline double calibrated(double delta,const double *p){
    const int k=(int)p[0];
    const double z=-tanh(.25*delta);
    double y=p[1]*z;
    for(int i=0;i<k;i++)y*=(z-p[i+2])/(1.-z*p[i+2]);
    return .5*delta+log1p(y)-log1p(-y);
}
