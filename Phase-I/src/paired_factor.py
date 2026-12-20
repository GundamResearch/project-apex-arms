"""Factor the stress difference into a symmetric mean over six substitution orders."""
from common import *
import paired_loads as cap,paired_segments as ps
from scipy.linalg import solve_triangular
from scipy.spatial import ConvexHull
from itertools import product,permutations
from statistics import median
from functools import lru_cache
import math
D=cap.DIR;B=tuple(ps.BODIES)
terms=('load','shape','area')
states=list(product([0,1],repeat=3))
def code(q):return ''.join(str(i)for i in q)
def factors(values):
    part={i:[]for i in range(3)}
    for pi in permutations(range(3)):
        state=[0,0,0]
        for i in pi:
            before=values[tuple(state)]
            state[i]=1
            part[i].append(values[tuple(state)]-before)
    x=dict(start=values[0,0,0],end=values[1,1,1],delta=values[1,1,1]-values[0,0,0])
    for i,k in enumerate(terms):
        x[k]=math.fsum(part[i])/6
        x[k+'_min']=min(part[i]);x[k+'_max']=max(part[i])
        # Independent subset weights of 1/3, 1/6, 1/6 and 1/3.
        direct=0.
        for a in states:
            if a[i]:continue
            u=list(a);u[i]=1
            direct+=(values[tuple(u)]-values[a])/(6. if sum(a)==1 else 3.)
        assert abs(direct-x[k])<1e-10
    x['error']=abs(x['delta']-math.fsum(x[k]for k in terms))
    assert x['error']<1e-10
    return x
def board(p):
    mask,pitch,ctr=p
    y,x=np.where(mask)
    xy=(np.c_[x,y]+.5-ctr)*pitch
    assert np.linalg.norm(xy.mean(axis=0))<1e-12
    a=pitch.prod()*len(x)
    return xy/np.sqrt(a),a
def qr_kernel(x,a):
    pts=x*np.sqrt(a);design=np.c_[np.ones(len(x)),pts[:,1],-pts[:,0]]
    # Solve the least-norm force distribution by a thin QR decomposition.
    Q,R=np.linalg.qr(design,mode='reduced')
    beta=solve_triangular(R,Q.T)*len(x)/a
    assert np.max(abs(beta@design*a/len(x)-np.eye(3)))<1.e-10
    return beta[:,ConvexHull(pts).vertices].copy()*1.e-6
def run(destination=D):
    start=time.perf_counter()
    record=readj(D/'summary.json')
    main=[v for v in readtab(ps.DATA/'paired.csv')if v['us']=='100']
    raw={(r['case'],r['body'],r['law']):r for r in readtab(ps.DATA/'by_law.csv')if r['us']=='100'and r['control']=='S4'}
    layout=readj(ps.DATA/'summary.json')['order']
    cache={};rows=[];inner=[]
    for m in main:
        for g in ps.LAWS:
            c=m['case']
            geom={}
            load={}
            for b in B:
                ident=c+'_'+b+'_'+g
                base=D/'runs'/ident
                r=readj(base/'meta.json')
                assert r['identity']==cap.descriptor((c,b,g)) and r['loads']==sha(base/'vertices.npz')
                xml=cap.ET.fromstring(cap.gzip.decompress(cap.source(c,b,g).read_bytes()))
                with np.load(base/'vertices.npz')as z:
                    for n in layout:
                        s,w=cap.matrix(xml,n)
                        geom[b,n]=s,board(w)
                        for axis in ('published','local'):
                            nm=n+'_'+axis
                            load[b,n,axis]=z[nm],z[nm+'_index']
            for part in ps.GROUP:
                names=[n for n in layout if part in n.lower()]
                assert len(names)==2
                vals={}
                group=dict(case=c,block=int(m['block']),law=g,section=part)
                for i,j,k in states:
                    l,h,a=B[i],B[j],B[k]
                    peak=-1;best={}
                    for n in names:
                        assert np.max(abs(geom['Stan',n][0]-geom['RC3B',n][0]))<1.e-9
                        pts=geom[h,n][1][0];area=geom[a,n][1][1]
                        # The metatarsal compartments have equal material areas, up to rounding of XML pitch.
                        if abs(area-geom['Stan',n][1][1])<1.e-14:area=geom['Stan',n][1][1]
                        stamp=(n,pts.tobytes(),area)
                        if stamp not in cache:cache[stamp]=qr_kernel(pts,area)
                        kernel=cache[stamp]
                        for axis in ('published','local'):
                            L,idx=load[l,n,axis]
                            force=L@kernel
                            t,v=np.unravel_index(np.abs(force).argmax(),force.shape)
                            value=force[t,v]
                            if abs(value)>peak:
                                peak=abs(value)
                                best=dict(shaft=n,axis=axis,step=int(idx[t])+1,stress=value,area_mm2=1e6*area,force_N=L[t,0],Mx_Nm=L[t,1],My_Nm=L[t,2])
                    vals[i,j,k]=peak
                    inner.append(dict(**group,state=code((i,j,k)),load=l,shape=h,area=a,peak=peak,**best))
                result=factors(vals)
                baseline=float(raw[c,B[0],g][part]);candidate=float(raw[c,B[1],g][part])
                gap=max(abs(result['start']-baseline),abs(result['end']-candidate))
                assert gap<1e-5,(c,g,part,gap)
                rows.append(dict(**group,**result,diagonal_error=gap))
    assert len(rows)==14*2*3 and len(inner)==672
    table(destination/'hybrids.csv',inner)
    table(destination/'terms.csv',rows)
    summary=[]
    for section,g in product(ps.GROUP,ps.LAWS):
        for drop in [0,1,2,3,4]:
            subset=[r for r in rows if r['section']==section and r['law']==g and r['block']!=drop]
            stats=dict(section=section,law=g,omit=drop,n=len(subset))
            for k in ('start','end','delta')+terms:
                data=[r[k] for r in subset]
                stats[k]=math.fsum(data)/len(data)
                stats[k+'_median']=median(data);stats[k+'_pos']=sum(v>0 for v in data)
                if k in terms:
                    stats[k+'_allpos']=sum(r[k+'_min']>0 for r in subset)
                    stats[k+'_allneg']=sum(r[k+'_max']<0 for r in subset)
            assert abs(stats['delta']-sum(stats[k]for k in terms))<1e-9
            summary.append(stats)
            if not drop:print(section,g,[round(stats[k],4) for k in ('start','end','delta')+terms],[(stats[k+'_pos'],stats[k+'_allpos'],stats[k+'_allneg'])for k in terms])
    table(destination/'effects.csv',summary)
    out=dict(source=sha(cap.PROTOCOL),cases=len(main),pairs=len(rows),states=len(inner),kernels=len(cache),
      max_diagonal=max(r['diagonal_error']for r in rows),max_addition=max(r['error']for r in rows),seconds=time.perf_counter()-start)
    writej(destination/'factor.json',out)
    print(out)
if __name__=='__main__':run()
