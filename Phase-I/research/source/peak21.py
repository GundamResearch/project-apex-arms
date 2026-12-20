"""Time-complete GPU replay on rounded sections, with a Fourier chord error bound.
The bound is for the interpolation of the numerical solution. It is NOT a
proof of the accuracy of the mechanics or of the boundary integral solve.
"""
from grid21 import *
from hist21 import *
from functools import lru_cache
from pathlib import Path
import cupy as cp
sys.path.insert(0,str(ROOT/'src'))
from monitor import Meter
THIS=Path(__file__).parent

@lru_cache(None)
def kernel():
    return cp.RawKernel((THIS/'max21.cu').read_text(encoding='utf8'),'field21')
def run_kernel(X,f):
    # f: n points x 3 unit coefficients, x0 includes 1/A and x3 includes sqrt(3)
    n,m=len(X),len(f)
    assert X.flags.c_contiguous and X.dtype==np.float64 and X.shape==(n,4)
    assert f.shape==(m,3) and f.dtype==np.float64
    a=cp.asarray(np.ascontiguousarray(X))
    b=cp.asarray(np.ascontiguousarray(f.T))
    y=cp.empty(n,'f8');i=cp.empty(n,'i4')
    st=cp.cuda.Event();ed=cp.cuda.Event();st.record()
    kernel()((n,),(256,),(a,b,y,i,np.int32(n),np.int32(m)))
    ed.record();ed.synchronize()
    return y.get(),i.get(),cp.cuda.get_elapsed_time(st,ed)
def chord(f,nn):
    # For a trigonometric interpolant on a grid with step 2*pi/n, each scalar
    # chord error is at most pi^2/(2 n^2) * sum |k^2 c_k|. Nyquist mode is
    # split equally between + and - for a real even-length FFT.
    out=[]
    for q in np.split(f,np.cumsum(nn)[:-1]):
        n=len(q)
        c=np.fft.fft(q,axis=0)/n
        k=np.fft.fftfreq(n,1./n)
        out.append((k*k)@abs(c)*(.5*math.pi**2/n**2))
    return np.max(out,axis=0)
def direct(x,f):
    normal=x[0]+f[:,0]*x[1]+f[:,1]*x[2]
    shear=x[3]*f[:,2]
    return np.hypot(normal,shear)
def reference(X,f,series):
    worst=0.;checks=0
    # Every history's maximum plus two unrelated times on the base grid.
    for vals,s in zip(X,series):
        for t in [int(np.argmax(s)),917,16519]:
            ref=float(np.max(direct(vals[t],f)))
            worst=max(worst,abs(ref-s[t]));checks+=1
    assert worst<1.e-8
    return worst,checks
def peaks(d,X,mults=(1,8,64),audit_base=True):
    t0=time.perf_counter()
    z,v,f,nn=boundary(d)
    steps=X.shape[1]
    assert steps>=16520
    a=np.require(X.copy(),dtype='f8',requirements='C')
    a[:,:,0]/=d['A'];a[:,:,3]*=np.sqrt(3.)
    err=chord(f,nn)
    lim=abs(a[:,:,1:]).max(axis=1)
    gap=np.hypot(lim[:,:2]@err[:2],lim[:,2]*err[2])
    n=len(a);allw=a.reshape(-1,4)
    index=np.arange(len(allw));ms=0.;visits=0
    history=[];best=np.zeros(n);base_y=None
    T=np.zeros(n,'i4');ix=np.zeros(n,'i4');upper=np.full(n,np.inf)
    tight=np.zeros(n)
    for it,m in enumerate(mults):
        if it:z,v,f,nn=boundary(d,mult=m)
        y,I,elapsed=run_kernel(allw if not it else allw[index],f)
        ms+=elapsed;visits+=len(index)*len(f);history.append(len(index))
        assert np.isfinite(y).all() and np.all(I>=0) and np.all(I<len(f))
        if not it:
            s=y.reshape(n,steps)
            if audit_base:cpudiff,checks=reference(a,f,s)
            else:cpudiff,checks=0.,0
            T=s.argmax(axis=1)
            ix=I.reshape(n,steps)[np.arange(n),T]
            best=s[np.arange(n),T];base_y=best.copy()
            upper=best+gap+1e-8
            keep=s+gap[:,None]+1e-8>=best[:,None]
            index=np.flatnonzero(keep)
        else:
            r=index//steps
            cols=np.r_[0,1+np.flatnonzero(np.diff(r)),len(r)]
            assert len(cols)==n+1
            pos=np.array([start+np.argmax(y[start:end])for start,end in zip(cols[:-1],cols[1:])])
            T=index[pos]%steps;ix=I[pos]
            assert np.all(y[pos]>=best-1e-8)
            best=y[pos]
            upper=np.minimum(upper,best+gap/(m*m)+1e-8)
            index=index[y+gap[r]/(m*m)+1e-8>=best[r]]
    nearest=allw[np.arange(n)*steps+T]
    normal=nearest[:,0]+nearest[:,1]*f[ix,0]+nearest[:,2]*f[ix,1]
    shear=nearest[:,3]*f[ix,2]/np.sqrt(3.)
    errpt=abs(np.hypot(normal,shear*np.sqrt(3.))-best).max()
    assert errpt<1.e-8 and np.all(upper+1e-9>=best)
    loop=np.searchsorted(np.cumsum(nn),ix,side='right')
    angle=(ix-np.cumsum([0]+nn)[loop])/np.array(nn)[loop]*2*np.pi
    stats=dict(series=n,steps=steps,visits=int(visits),gpu_ms=ms,CPU_fields=checks,
         cpu_err=cpudiff,selected_err=errpt,wall_s=time.perf_counter()-t0,N=sum(nn)//mults[-1],
         grid=':'.join(map(str,mults)),retained=':'.join(map(str,history)),gap0=gap.max(),
         final_gap=(upper-best).max(),grid_shift=abs(base_y-best).max())
    rows=[]
    for k,t in enumerate(T):
        j=ix[k]
        rows.append(dict(peak=best[k],upper=upper[k],step=int(t+1),base=base_y[k],site=j,loop=loop[k],angle=angle[k],
                    x=z[j].real,y=z[j].imag,p1=f[j,0],p2=f[j,1],s=f[j,2],normal=normal[k],shear=shear[k],
                    F=X[k,t,0],Mx=X[k,t,1],My=X[k,t,2],T=X[k,t,3]))
    return rows,stats

def collect(d,keys,X,b,src,j,w,mults=(1,8,64),case_sha=None):
    pts,stats=peaks(d,X,mults)
    meta=dict(sigma=w,body=b,loads=src,region=REGIONS[j])
    rows=[]
    if case_sha is None:case_sha=sources()
    for (case,law,k),r in zip(keys,pts):
        if k<3:
            for q in ['p1','Mx','y']:r[q]*=-1
        rows.append(dict(case=case,law=law,shaft=k,**meta,**r,load_sha=case_sha[case,src,law]))
    return rows,{**meta,**stats}
def test(w=5.):
    h=loadhist(['P01','Q02'],'SB')
    for b,j in itertools.product('SB',REGIONS):
        d=read21(b,j,w);keys,X=matrix21(h,b,j)
        a,q=collect(d,keys,X,b,b,j,w)
        print(b,j,q,[(r['case'],r['law'],r['shaft'],round(r['peak'],3))for r in a[:4]])
def run(scope='all',mults=(1,8,64)):
    t=time.perf_counter()
    widths=SIGMAS if scope=='all' else [float(w)for w in scope.split(',')]
    dev=cp.cuda.Device()
    print('GPU',cp.cuda.runtime.getDeviceProperties(dev.id)['name'],dev.compute_capability)
    label='21_replay' if scope=='all' else '21_replay_'+scope.replace(',','_')
    rows=[];stats=[]
    with Meter(label,.21)as meter:
        meter.stage='read384'
        hist=loadhist()
        # warm up isolated from recorded kernel times
        run_kernel(np.ones((2,4)),np.ones((31,3)))
        blocks={(b,j):matrix21(hist,b,j)for b,j in itertools.product('SBL',REGIONS)}
        del hist
        for w in widths:
            meter.stage='sigma_'+str(w)
            for b,j in itertools.product('SBL',REGIONS):
                d=read21(b,j,w)
                for src in ['S','B']if b!='L' else ['L']:
                    keys,X=blocks[src,j]
                    a,q=collect(d,keys,X,b,src,j,w,mults)
                    rows.extend(a)
                    stats.append(q)
                    print(w,b,j,src,'%.1fs %.1fms %.3g MPa'%(
                          time.perf_counter()-t,q['gpu_ms'],q['final_gap']),q['retained'],flush=True)
            csvout(label+'_peaks.csv',rows);csvout(label+'_cost.csv',stats)
    print('finished',len(rows),sum(q['visits']for q in stats),'visits in',time.perf_counter()-t,'seconds')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true');p.add_argument('--scope',default='all')
    a=p.parse_args();test()if a.test else run(a.scope)
