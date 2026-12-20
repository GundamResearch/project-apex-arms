    const double *pu=tab+204,*pv=pu+4*nq,*size=pv+4*nq;
    const double u=exp(-U),v=exp(-V),com=exp(-x*tab[28]);
    const double du=1.-u,dv=1.-v;
    for(int i=0;i<m->g;i++){
        const double gain=pow(1.+com*size[i],-1./tab[28]);
        int j=i*m->d,end=j+m->d;
#ifdef APEX_AVX512
        for(;j+8<=end;j+=8){
            __m512d ou=_mm512_set1_pd(u),ov=_mm512_set1_pd(v);
            __m512d au=_mm512_set1_pd(du),av=_mm512_set1_pd(dv);
            __m512d nu=_mm512_fmadd_pd(au,_mm512_loadu_pd(pu+j+3*nq),_mm512_mul_pd(ou,_mm512_loadu_pd(pu+j)));
            __m512d nv=_mm512_fmadd_pd(av,_mm512_loadu_pd(pv+j+3*nq),_mm512_mul_pd(ov,_mm512_loadu_pd(pv+j)));
            __m512d lu=_mm512_fmadd_pd(au,_mm512_loadu_pd(pu+j+nq),ou);
            __m512d hu=_mm512_fmadd_pd(au,_mm512_loadu_pd(pu+j+2*nq),ou);
            __m512d lv=_mm512_fmadd_pd(av,_mm512_loadu_pd(pv+j+nq),ov);
            __m512d hv=_mm512_fmadd_pd(av,_mm512_loadu_pd(pv+j+2*nq),ov);
            __m512d top=_mm512_mul_pd(nu,nv);
            __m512d bottom=_mm512_mul_pd(_mm512_mul_pd(lu,hu),_mm512_mul_pd(lv,hv));
            __m512d total=_mm512_div_pd(_mm512_mul_pd(_mm512_set1_pd(search),top),bottom);
            _mm512_storeu_pd(r+j,total);
            _mm512_storeu_pd(r+nq+j,_mm512_mul_pd(total,_mm512_set1_pd(gain)));
        }
#endif
        for(;j<end;j++){
            const double nu=u*pu[j]+du*pu[j+3*nq],nv=v*pv[j]+dv*pv[j+3*nq];
            const double lu=u+du*pu[j+nq],hu=u+du*pu[j+2*nq];
            const double lv=v+dv*pv[j+nq],hv=v+dv*pv[j+2*nq];
            r[j]=search*(nu*nv)/((lu*hu)*(lv*hv));
            r[nq+j]=r[j]*gain;
        }
    }
}
