"""Independent section search against both archived contact formulations.
The support function is evaluated on the convex hull of exact time histories using FP64.
"""
from robust_loads import *
from scipy.ndimage import label
import cupy as cp
from monitor import Meter
from functools import lru_cache
import math
BUD=np.array(K[5:8]);MAXS=1.34;MINS=.76
orig=[describe(*source(k))[1] for k in range(3)]
AREAS=np.array([s['area'] for s in orig])
PR=np.array([float(r['prism_volume_l']) for r in readtab(RES/'body_audit/shafts.csv')[:3]])
SMULT=np.linspace(np.sqrt(MINS),np.sqrt(MAXS),9)
COARSE=np.arange(76,135)/100
def ring(u,v,power,inner):
    y,x=np.mgrid[:v,:u]
    r=((x+.5)/u)**power+((y+.5)/v)**power
    q=(r<=1)&(r>=inner**power)
    half=np.c_[q[:,::-1],q]
    return np.pad(np.vstack((half[::-1],half)),2)
def coeff(points,dx,dy):
    line=np.c_[points[:,1],-points[:,0]]
    B=np.linalg.solve(line.T@line*(dx*dy),line[ConvexHull(points).vertices].T).T
    return B
def breadth(p,dx,dy):
    return (np.ptp(p[:,0])+dx,np.ptp(p[:,1])+dy,np.linalg.norm(abs(p)+[dx/2,dy/2],axis=1).max())
def geometry_library():
    opts=[];B=[];seen=set();t0=time.perf_counter()
    for v in [20,22,24]:
        for u in range(16,32):
            for pow10 in range(16,39):
                p=pow10/10
                for inside in range(35,86,2):
                    h=inside*.01
                    a=ring(u,v,p,h)
                    key=(a.shape,a.tobytes())
                    if key in seen:continue
                    seen.add(key)
                    da=1./a.sum()
                    dx=np.sqrt(da)
                    thick=(1-h)*min(u,v)*dx*min(1.,2**(.5-1/p))
                    if thick*np.sqrt(max(AREAS)*MAXS)<.015:continue
                    if label(a)[1]!=1 or label(~a)[1]!=2:continue
                    y,x=np.where(a)
                    pts=np.c_[x-x.mean(),y-y.mean()]*dx
                    size=breadth(pts,dx,dx)
                    def space(k):
                        return max(m/s for m,s in zip(size,[orig[k]['width'],orig[k]['depth'],orig[k]['corner_radius']]))*np.sqrt(AREAS[k])
                    if all(space(k)*np.sqrt(MINS)>1.30 for k in range(3)):continue
                    b=coeff(pts,dx,dx)
                    B.append(b);opts.append(dict(ix=len(opts),family='shell',u=u,v=v,exponent=p,inner=h,aspect=1.,unit_wall=thick,
                           unit_w=size[0],unit_d=size[1],unit_R=size[2],pixels=int(len(pts)),unit_peak_per_Nm=np.max(np.linalg.norm(b,axis=1))))
    shell=len(opts)
    for k in [1,2]:
        for aspect in np.arange(69,147)/100:
            mask,dx=source(k)
            pts,_=describe(mask,dx)
            tx=np.sqrt(aspect);ty=1./tx
            x0=dx/np.sqrt(AREAS[k])
            pts=pts*[tx,ty]/np.sqrt(AREAS[k])
            b=coeff(pts,x0*tx,x0*ty)
            B.append(b);size=breadth(pts,x0*tx,x0*ty)
            opts.append(dict(ix=len(opts),family='native'+str(k),u=0,v=0,exponent=0.,inner=0.,aspect=aspect,unit_wall=-1.,
                     unit_w=size[0],unit_d=size[1],unit_R=size[2],pixels=int(len(pts)),unit_peak_per_Nm=np.max(np.linalg.norm(b,axis=1))))
    print('templates',len(opts),'hull vertices',sum(map(len,B)),'seconds',round(time.perf_counter()-t0,3),flush=True)
    table(RB/'templates.csv',opts)
    return opts,B,shell
def envelope(B):
    ker=cp.RawKernel((ROOT/'src/robust.cu').read_text('utf8'),'boundstress',options=('--std=c++17',))
    points=cp.asarray(np.ascontiguousarray(np.vstack(B)))
    offsets=cp.asarray(np.cumsum([0]+list(map(len,B)),dtype='i4'))
    values={}
    cloud=np.load(RB/'clouds.npz')
    for task in ['nominal','robust']:
        for k in range(3):
            start=cp.cuda.Event();end=cp.cuda.Event()
            v=cloud[task+str(k)]
            L=cp.asarray(v*np.array([1./AREAS[k],AREAS[k]**-1.5,AREAS[k]**-1.5])*1.e-6)
            ans=cp.empty((len(B),9),'f8')
            ker.compile()
            start.record()
            ker((len(B),),(128,),(L,np.int32(len(v)),points,offsets,ans,np.float64(SMULT[0]),np.float64(SMULT[1]-SMULT[0]),cp.asarray(SMULT)))
            end.record();end.synchronize()
            vals=cp.asnumpy(ans)
            duration=cp.cuda.get_elapsed_time(start,end)
            print(task,k,len(v),'GPU ms',round(duration,3),flush=True)
            values[task+str(k)]=vals
    np.savez_compressed(RB/'upper.npz',**values)
    return values,cloud
def legal(opts,cap,k,family):
    factor=np.sqrt(AREAS[k])
    ratios=np.array([[o['unit_w']/orig[k]['width'],o['unit_d']/orig[k]['depth'],o['unit_R']/orig[k]['corner_radius']] for o in opts])*factor
    wall=np.array([o['unit_wall'] for o in opts])*factor
    bend=np.array([o['unit_peak_per_Nm'] for o in opts])/(AREAS[k]**1.5*orig[k]['pure_bending_max'])
    good=np.array([o['family']==('shell' if (k==0 or family=='U') else 'native'+str(k)) for o in opts])
    lo=np.maximum(MINS,np.where(wall>0,(.015/wall)**2,MINS))
    hi=np.minimum(MAXS,(cap/ratios.max(1))**2)
    return lo,hi,ratios,bend,good
def find(opts,values,k,areas,cap,family):
    A=np.array(areas);c0,c1,ratios,bend,typeok=legal(opts,cap,k,family)
    loc=np.where(typeok&(c0<=c1))[0]
    r=np.zeros((len(areas),2))
    for j,a in enumerate(A):
        valid=loc[(c0[loc]<=a+1.e-12)&(c1[loc]>=a-1.e-12)]
        if not len(valid):r[j]=[1.e8,0];continue
        x=np.sqrt(a);low=np.clip(np.searchsorted(SMULT,x)-1,0,7)
        v=(x-SMULT[low])/(SMULT[low+1]-SMULT[low])
        costs=(values[valid,low]*(1-v)+values[valid,low+1]*v)/(x**3)
        arg=np.argmin(costs);r[j,:]=costs[arg],valid[arg]
    return r
def search(opts,B,tables,cloud,task,cap,family):
    # Fix distal area ratios on the grid; proximal ratio is determined by mass.
    b,c=np.meshgrid(COARSE,COARSE)
    b=b.ravel();c=c.ravel()
    a=1.-(BUD[1]*(b-1)+BUD[2]*(c-1))/BUD[0]
    entries=np.c_[a,b,c]
    ok=(a>=MINS-1e-12)&(a<=MAXS+1e-12)&((entries-1.)@PR<=1.e-10)
    entries=entries[ok]
    scores=[];ids=[]
    for k in range(3):
        areas,back=np.unique(entries[:,k],return_inverse=True)
        result=find(opts,tables[task+str(k)],k,areas,cap,family)
        scores.append(result[back,0]);ids.append(result[back,1].astype(int))
    scores=np.stack(scores,1);ids=np.stack(ids,1)
    valid=(scores<1.e6).all(1)
    code=('N' if task=='nominal' else 'B')+family+str(int(round((cap-1.)*100)))
    np.savez_compressed(RB/(code+'_grid.npz'),area=entries,score=scores,ix=ids,usable=valid)
    assert np.any(valid)
    j=np.lexsort((scores.sum(1),scores.max(1)))[0]
    choice=ids[j];ax=entries[j];patterns={};motor=X0.copy();motor[19:22]=ax;seg=[]
    for k,key in enumerate(KEYS):
        item=opts[choice[k]]
        lo,hi,ratios,bend,_=legal(opts,cap,k,family)
        if item['family']=='shell':
            mask=ring(item['u'],item['v'],item['exponent'],item['inner'])
            dx=np.sqrt(AREAS[k]/mask.sum())
            patterns[key]=dict(rows=rows_mask(mask),pixel_m=dx,summary=item)
        else:
            motor[k+27]=item['aspect']
        L=cloud[task+str(k)]
        calc=L[:,0]/(ax[k]*AREAS[k])
        bendmax=(L[:,1:]@B[choice[k]].T).max(1)/((ax[k]*AREAS[k])**1.5)
        exact=float((calc+bendmax).max()*1.e-6)
        assert exact<=scores[j,k]+1.e-6
        seg.append(dict(shaft=key,template=choice[k],native=item['family']!='shell',aspect=item['aspect'],exact_stress=exact,
                upper=scores[j,k],excess=scores[j,k]-exact,span=ratios[choice[k]]*np.sqrt(ax[k]),ratio=ax[k],
                wall_mm=item['unit_wall']*np.sqrt(AREAS[k]*ax[k])*1000 if item['unit_wall']>0 else None,
                relative_bend=bend[choice[k]]/ax[k]**1.5))
    path=PAT/f'{code}.json'
    writej(path,dict(name=code,patterns=patterns))
    qq=evaluate(motor,detail=True)
    assert abs(sum(K[:]*qq['shape']['bone_ratio'])-sum(K))<1.e-7 and abs(ax@BUD-sum(BUD))<1e-8
    assert abs(qq['shape']['mass']-M0)<1e-7
    out=dict(name=code,criteria=task,family=family,cap=cap,area=ax,budget_kg=BUD@ax,prism_change_pct=100*(PR@ax/sum(PR)-1),
            entries=len(entries),feasible_grid=int(valid.sum()),qualified=qq['feasible'],max_envelope=max(max(d['span']) for d in seg),
            objective=max(d['exact_stress'] for d in seg),cases=seg,a=motor,sha=sha(path))
    print(code,ax.round(3),np.round([d['exact_stress'] for d in seg],3),'span %.4f fit %.5f'%(out['max_envelope'],qq['feasible']),flush=True)
    return out
def main():
    t=time.perf_counter()
    designs={}
    with Meter('robust_shape',.2) as mon:
        mon.stage='raster'
        opts,B,shell=geometry_library()
        mon.stage='cuda'
        tbl,cloud=envelope(B)
        mon.stage='allocation'
        for task in ['nominal','robust']:
            for cap in [1.20,1.30]:
                for fam in ['R','U']:
                    choice=search(opts,B,tbl,cloud,task,cap,fam)
                    designs[choice['name']]=choice
                    writej(RB/'plans.json',designs)
    ngrid=sum(d['entries'] for d in designs.values())
    meta=dict(assigned=len(designs),shell_shapes=shell,n_templates=len(opts),sets=ngrid,
        valid=sum(d['feasible_grid'] for d in designs.values()),force_cases=len(opts)*6,
        max_chord_over_MPa=max(q['excess'] for d in designs.values() for q in d['cases']),seconds=time.perf_counter()-t)
    table(RB/'winners.csv',[{k:v for k,v in d.items() if k not in ['a','cases','area','sha']}|dict(thigh=d['area'][0],shank=d['area'][1],pes=d['area'][2]) for d in designs.values()])
    writej(RB/'optimization.json',meta)
    checkpoint('robust_search',**meta)
if __name__=='__main__':main()