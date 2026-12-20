if(breeding<m->lo[k]||breeding>m->hi[k]){
                diag[14+k]+=1.;
                if(diag[20]==0.)diag[20]=tick;
                if(project){
                    const double bound=fmax(m->lo[k],fmin(m->hi[k],breeding));
                    const double dx=(bound-breeding)/(2*L);
                    for(int r=0;r<2*L;r++)z[r]+=dx;
                    breeding=bound;
                }
            }
            val[k]=breeding+sd[k+3]*gauss(rng);
            if(val[k]<m->lo[k]||val[k]>m->hi[k]){
                diag[17+k]+=1.;
                if(diag[21]==0.)diag[21]=tick;
            }
