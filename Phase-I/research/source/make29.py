"""Full factorization of the finite cylinder challenge. Interfaces are planar.
All designs and loads are pre-existing inputs. Repeated shapes factor once.
"""
from solid29 import *
from map27 import OUT,csvout,csvin,jread,djson,sha,map27
from monitor import Meter
import itertools,os,json,zipfile
from pathlib import Path
BODIES29=('S15','C','T25','R25','D27','W27','E27','F27')
EDGES={5:BODIES29,3:('S15','C','R25','D27','E27')}
GROUPS29={'a':(32,2,6),'b':(64,3,7),'c':(96,4,8),'d':(128,5,9)}
DIR=OUT/'solid29'
def canonical(b,j):
    if j==5:return b
    return {'T25':'R25','W27':'D27','F27':'E27'}.get(b,b)
def key29(b,j,grid,factor=0):
    return f'{canonical(b,j)}_{REGIONS[j]}_{grid}_{int(1100*2**factor)}'
def bank29(b,j,grid,factor=0):
    return DIR/(key29(b,j,grid,factor)+'.npz')
def read29(b,j,grid,factor=0):
    p=bank29(b,j,grid,factor)
    with np.load(p)as tab:
        count=int(tab['count'])
        q=[{k:tab[k+str(i)]for k in ('u','dm','dp','K','con','D','z','span')}for i in range(count)]
    return q
def store29(path,parts):
    d={k+str(i):v[k]for i,v in enumerate(parts)for k in ('u','dm','dp','K','con','D','z','span')}
    if path.exists():
        with np.load(path)as t:
            for k,v in d.items():assert np.max(abs(t[k]-v))<1e-6
        return
    tmp=path.with_suffix('.partial.npz')
    np.savez_compressed(tmp,count=len(parts),**d)
    tmp.replace(path)
def result(qs,loc,side=0):
    cap= center29(qs)[0]
    coords=[];full=[]
    for z in qs:
        x,d,_=sample29(z,cap,loc,side)
        full.append(d);coords.append(x)
    return np.concatenate(coords),np.concatenate(full)
def circle29(tag,gpu=True):
    nt,nr,ex=GROUPS29[tag]
    y=block29((100.,70.),nt,nr,1100/(2**ex),[ex],elasticity(.30),gpu)[ex]
    c,m,err=center29([y])
    x,u,det=sample29(y,c,(np.linspace(-1,1,5),np.linspace(-1,1,5)))
    A=np.pi*(100**2-70**2);J=np.pi/2*(100**4-70**4)
    ideal=np.zeros_like(u)
    ideal[:,2,0]=1./A;ideal[:,2,1]=2000*x.imag/J;ideal[:,2,2]=-2000*x.real/J
    ideal[:,4,3]=1000*x.real/J;ideal[:,5,3]=-1000*x.imag/J
    nu=.30
    for col,rot in [(4,1),(5,1j)]:
        z=x/rot;k=.75+nu/2
        p=-(3*z.real**2+z.imag**2)/4+k*(100**2+70**2)
        ans=rot*(p-.5j*z.real*z.imag-k*100**2*70**2/np.conj(z)**2-nu*.5*z*z)/((1+nu)*J)
        ideal[:,4,col]=ans.imag;ideal[:,5,col]=ans.real
    a,b=(np.linalg.norm(Mises()@v,axis=1)for v in (u,ideal))
    peak=a.max(0)/b.max(0)-1
    dev=abs(u-ideal).max(axis=(0,1))/abs(ideal).max(axis=(0,1))
    print('Circle',tag,np.around(peak,7),'largest field error',dev.max(),flush=True)
    return dict(grid=tag,cells=y['cells'],dofs=y['dofs'],balance=abs(m[0]-np.eye(6)).max(),
             max_field_error=dev.max(),axial=peak[0],Mx=peak[1],My=peak[2],T=peak[3],Vx=peak[4],Vy=peak[5],
             solver=y['solve_error'],seconds=y['wall_s'])
def build(b,j,tag,extra=(0,),gpu=True):
    nt,nr,ex=GROUPS29[tag]
    f=DIR/(key29(b,j,tag)+'.json')
    if f.exists():
        u=jread(f)
        assert all(sha(bank29(b,j,tag,z))==r['field_hash']for z,r in zip(extra,u))and len(u)==len(extra)
        return u
    dt=time.perf_counter()
    Q=fixed27(b,j)
    if b!=canonical(b,j):assert map27(b,j)==map27(canonical(b,j),j)
    levels=[ex+a for a in extra]
    parts=[block29(p,nt,nr,1100./2**ex,levels,elasticity(),gpu)for p in Q['sec']]
    out=[]
    for shift,level in zip(extra,levels):
        qs=[v[level]for v in parts]
        cap,m,err=center29(qs)
        name=key29(b,j,tag,shift)
        p=bank29(b,j,tag,shift)
        store29(p,qs)
        A=sum(x['geometry']['area']for x in qs)
        area_err=A/Q['A']-1
        centroid=abs(sum((x['geometry']['cx']+1j*x['geometry']['cy'])*x['geometry']['area'] for x in qs)/A)
        bal=abs(m.sum(0)-np.eye(6)).max()
        ix=sum(q['geometry']['Ixx']for q in qs)
        iy=sum(q['geometry']['Iyy']for q in qs)
        a=dict(name=name,body=b,j=j,region=REGIONS[j],span_mm=1100*2.**shift,grid=tag,nt=nt,nr=nr,nz=2**level,
               hexes=sum(q['cells']for q in qs),dofs=sum(q['dofs']for q in qs),interfaces=sum(q['m']for q in qs),
               cap_residual=err,solve=max(q['solve_error']for q in qs),symmetry=max(q['symmetry']for q in qs),balance=bal,
               area_error=area_err,centroid_mm=centroid,moment_error=max(abs(ix/Q['I'][0]-1),abs(iy/Q['I'][1]-1)),
               vx_share=m[0,4,4],vy_share=m[0,5,5],cross_xy=m[0,4,5],cross_yx=m[0,5,4],torsion_share=m[0,3,3],
               x_bending_share=m[0,1,1],y_bending_share=m[0,2,2],
               field_hash=sha(p),seconds=time.perf_counter()-dt)
        out.append(a)
        print('built',name,'dof',a['dofs'],'force err %.4g, area %.3g, centre %.3g, time %.1f'%(bal,area_err,centroid,a['seconds']),flush=True)
    djson(f,out)
    return out
def launch29(tag):
    DIR.mkdir(exist_ok=True)
    rows=[];t0=time.perf_counter()
    with Meter('29_build_'+tag,.5)as m:
        m.stage='calibration_'+tag
        c=circle29(tag)
        csvout(f'29_circle_{tag}.csv',[c])
        for b in BODIES29:
            for j in (5,3):
                if b not in EDGES[j]:
                    assert map27(b,j)==map27(canonical(b,j),j)
                    continue
                m.stage=b+'_'+REGIONS[j]
                rows+=build(b,j,tag,(-1,0,1,2)if tag in ('b','c')else(0,))
                csvout(f'29_build_{tag}.csv',rows)
    print(tag,len(rows),'max force',max(r['balance']for r in rows),'seconds',time.perf_counter()-t0)
if __name__=='__main__':launch29(sys.argv[1])
