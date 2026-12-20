"""Re-establish strictly positive clearance at all previously exterior measured path points.
Same MR mass, same six body and driver shapes. A new nominal training set and new seeds.
"""
from common import *
import clearance as sc,robust as rb,medulla as md,margin_capture as cap,path_audit as pa
from scipy.ndimage import label,binary_fill_holes
from scipy.spatial import ConvexHull
from scipy.signal import sosfilt,butter
from scipy.stats import qmc
from monitor import Meter
from argparse import ArgumentParser
OUT=RES/'respace'
TGT={'MD3TC5-H0':['S4','G19'],'MD5TC2-C2':['S4']}
SEEDS=[694431,694432]
G=32;POW=13
CELL=.0005
R=CELL/np.sqrt(2.)
def points():
    samples=[];zeta=[]
    inputs=[pa.OUT/(k+'_crossings.npz') for k in ('Stan','Stan_box085','Stan_disk085','Stan-H0_P00_disk_G19','Stan-H0_P00_box_G19')]
    for k,controls in TGT.items():
        for ctrl in controls:
            for g in cap.CONTACT:inputs.append(RES/'extra_paths'/(k+'_'+g+'085_'+ctrl+'_crossings.npz'))
    for src in inputs:
        if src.is_file():x=np.load(src)['data'].astype('f8')
        else:
            key=src.name.replace('_crossings.npz','')
            assert key.startswith('Stan-H0_P00')
            x=pa.audit(key,pa.catalog()[key],48,False,True)[3]
            src=pa.catalog()[key][1]/'trace.npz'
        use=x[(x[:,10]==1)&(x[:,2]%3==0)].copy()
        use[use[:,2]==3,4]*=-1
        selected=use[np.linalg.norm(use[:,3:5],axis=1)<.158]
        samples.append(selected[:,[3,4,8]])
        zeta.append(dict(source=src.relative_to(ROOT).as_posix(),n=len(use),exact=len(selected),external=sum(selected[:,8]>0)))
    assert sc.LIMITS[2]+R+.0002<.158
    cloud=np.vstack(samples)
    integer=np.column_stack([np.rint(cloud[:,:2]/CELL),cloud[:,2]>0]).astype('i4')
    keys,idx=np.unique(integer,axis=0,return_inverse=True)
    far=np.full(len(keys),-np.inf)
    np.maximum.at(far,idx,cloud[:,2])
    xy=np.c_[keys[:,:2]*CELL,far]
    assert np.array_equal(cloud[:,2]>0,xy[idx,2]>0)
    assert np.max(np.linalg.norm(cloud[:,:2]-xy[idx,:2],axis=1))<=R+1.e-13
    assert np.all(cloud[:,2]<=xy[idx,2])
    table(OUT/'clouds.csv',zeta)
    return xy,cloud
def hull(L):
    scaled=np.maximum(abs(L).max(0),1.e-10)
    return L[ConvexHull(L/scaled).vertices]
def rotate(h,angle):
    v=np.deg2rad(angle)
    return h@np.array([[1,0,0],[0,np.cos(v),-np.sin(v)],[0,np.sin(v),np.cos(v)]])
def support(h):
    # Directional extreme points. Both signs are used. Every winner sees ALL hull vertices in the final pass.
    r=np.arange(256)*np.pi/128.
    vec=np.column_stack([np.ones_like(r),np.cos(r),np.sin(r)])
    z=np.concatenate([vec*[a,1.,1.] for a in [0.,.005,.015,.03,.05,.1,.25,1.]])
    scaled=h/abs(h).max(0)
    idx=np.unique(np.concatenate([np.argmax(scaled@k.T,0) for k in np.array_split(z,32)]))
    return hull(np.vstack([h[idx],-h[idx]]))
def loads(k):
    samples=[]
    for ctrl in TGT[k]:
        for g in cap.CONTACT:
            for j,(name,board,raw) in enumerate(cap.streams(k,ctrl,g)):
                if j%3:continue
                Z=sosfilt(butter(2,5.,fs=1.e4,output='sos'),raw[:,:,:3],axis=0)
                Z[:,:,1]*=-1 if j==3 else 1
                for i in range(2):samples.append(hull(Z[:,i]))
    h0=hull(np.vstack(samples))
    full=hull(np.vstack([h0,-h0]))
    large=hull(np.vstack([rotate(full,a) for a in [-5.,0.,5.]]))
    return full,large
def prepare():
    OUT.mkdir(exist_ok=True)
    xy,cloud=points()
    print('path data',xy.shape,cloud.shape,flush=True)
    for k in TGT:
        f,wide=loads(k)
        sm=support(f);sw=support(wide)
        p=readj(RES/'medulla/plans.json')[k[:3]]
        d=dict(xy=xy,full_points=cloud,area=np.array([p['budget']]),distal=np.zeros(1),zero_full=f,wide_full=wide,zero=sm,wide=sw,parent=np.array(p['geometry']))
        np.savez_compressed(OUT/(k+'.npz'),**d)
        print('lengths',k,[len(x) for x in (f,wide,sm,sw)],flush=True)
def demerit(z):
    penalty=1e3*(np.maximum(0.,.015-z[:,7])+np.maximum(z[:,8:11]-sc.LIMITS,0.).sum(1))
    req=z[:,13]*1e3+R*1000+.2
    inc=z[:,14]*1e3+R*1000-5.
    terms=np.stack([np.maximum(req,inc),np.maximum(req+.5,inc),np.maximum(req,inc+1.),np.maximum(req+1.,inc+.25)],1)
    return z[:,11],penalty[:,None]+np.maximum(0.,terms)
def score_full(d,mask,pitch):
    y,x=np.where(mask);ctr=np.array([x.mean()+.5,y.mean()+.5]);ds=np.array([pitch,pitch])
    board=(mask,ds,ctr)
    B=cap.stencil(board)
    def upper(load):
        return max(abs(load[j:j+1024]@B).max() for j in range(0,len(load),1024))*1.e-6
    empty=binary_fill_holes(mask)
    assert np.all(empty|~mask)
    assert label(mask)[1]==1 and label(~mask)[1]==2
    width=md.distances(md.web([~empty,empty&~mask]),ds.reshape(1,2))[0,0]
    assert width>=.015-1.e-10,width
    return dict(whole_MPa=upper(d['zero_full']),wide_MPa=upper(d['wide_full']),wall_mm=width*1000)
def validate(d,src):
    x=src['design'];v=src['stats'];q,ref,pitch,raw,diff=sc.verify(d,x,v,True)
    assert ref['width']<=sc.LIMITS[0]+1.e-12 and ref['depth']<=sc.LIMITS[1]+1.e-12 and ref['corner_radius']<=sc.LIMITS[2]+1.e-12
    row=score_full(d,q,pitch)
    cloud=d['full_points']
    y,u=np.where(q);board=q,np.array([pitch,pitch]),np.array([u.mean()+.5,y.mean()+.5])
    gap=pa.sd(board,cloud[:,:2]);ext=cloud[:,2]>0.
    clear=gap[ext].min()*1.e3
    additive=np.max(cloud[~ext,2]-gap[~ext])*1.e3
    assert clear>=.2-1.e-6 and additive<=5.+1.e-6,(clear,additive)
    assert clear>=(-v[13]-R)*1000-1.e-7 and additive<=(v[14]+R)*1000+1.e-7
    row.update(min_clear_mm=clear,old_mm=additive,err=diff[11],distance_error=diff[12:].max(),nx=int(q.sum()),pitch_m=pitch)
    return row,q
def evolve(d,s,k,branch,method,seed,met):
    t0=time.perf_counter()
    N=1<<POW;tag=f'R{k[2]}_{branch}_{method}_{seed}'
    folder=OUT/'samples';folder.mkdir(exist_ok=True)
    met.stage=tag
    rng=np.random.default_rng(seed)
    seq=qmc.Sobol(sc.DIMS,scramble=True,seed=seed)
    log=[];best=None;elite=[]
    for g in range(G):
        if method=='S' or not g:
            x=seq.random(N);parents=np.full((N,3),-1,'i4')
            if method=='E':
                h=N//4
                x[:h]=d['parent']+rng.normal(size=(h,15))*rng.choice([.003,.008,.024,.075],size=(h,1))
                x[:h]=1.-abs((x[:h]%2.)-1.)
                x[0]=d['parent'];parents[:h]=-2
        else:
            x,parents=sc.evolve(rng,g,N,H,U,C,P)
        # No variable allocation. The final coordinate is unused and always fixed.
        x[:,-1]=0.
        raw=np.rint(x*65535.).astype('u2')
        x=raw/65535.
        z=s.score(x);b,c=demerit(z)
        if method=='E':
            if not g:H=np.arange(N);U=x;C=b;P=c
            else:H=np.r_[H,np.arange(N)+N*g];U=np.vstack([U,x]);C=np.r_[C,b];P=np.vstack([P,c])
            keep=[]
            for j in range(4):
                keep.extend(np.lexsort((C,P[:,j]))[:N//6])
                keep.extend(np.argsort(C+P[:,j]*(1.2+.18*g))[:N//5])
            idx=np.unique(keep)
            H,U,C,P=H[idx],U[idx],C[idx],P[idx]
        sample=f'{tag}_{g:02d}.npz'
        data=dict(genes=raw,parents=parents.astype('i4'))
        # Pure Sobol sequences are identical across training panels. Share that genome archive.
        if method=='S' and (branch!='zero' or k[2]!='3'):
            shared=f'R3_zero_S_{seed}_{g:02d}.npz'
            assert np.array_equal(np.load(folder/shared)['genes'],raw)
            data=dict(shared=shared)
        np.savez_compressed(folder/sample,scores=z[:,7:16].astype('f4'),**data)
        sort=np.lexsort((b,c[:,0]))
        i=sort[0]
        row=dict(tag=tag,key=k,seed=seed,method=method,branch=branch,generation=g,index=int(i),samples=N,eligible=int((c[:,0]==0.).sum()),
           violation=c[i,0],sparse_peak=b[i],clear_mm=-z[i,13]*1.e3,old_mm=z[i,14]*1.e3)
        log.append(row)
        for j in sort[:8]:
            if c[j,0]==0.:
                elite.append(dict(design=x[j].copy(),stats=z[j].copy(),frame=g,index=int(j),origin=tag))
        if g%8==7:
            table(OUT/(tag+'.csv'),log)
            print(tag,g+1,'ok',row['eligible'],'peak',round(row['sparse_peak'],4),'violation',round(row['violation'],4),'s',round(time.perf_counter()-t0,1),flush=True)
    # Full load confirmation of the best unique sections. All untested scores bound the full objective from below.
    marks=set();exact=[];best=1.e10
    goal='whole_MPa' if branch=='zero' else 'wide_MPa'
    for e in sorted(elite,key=lambda a:a['stats'][11]):
        if best<=e['stats'][11]+1.e-10:break
        m,_=sc.structure(e['design']);h=hashlib.sha256(m.tobytes()).hexdigest()
        if h in marks:continue
        marks.add(h)
        check=score_full(d,m,e['stats'][1]);assert check[goal]>=e['stats'][11]-1.e-8
        e['exact']=check;e['mask']=h;exact.append(e)
        best=min(best,check[goal])
    out=dict(tag=tag,seed=seed,branch=branch,method=method,source=k,key=k,eligible=sum(r['eligible'] for r in log),
             n=N*G,checked=len(exact),time_s=time.perf_counter()-t0,best=best if exact else None)
    el=min(exact,key=lambda e:e['exact'][goal]) if exact else None
    writej(OUT/(tag+'_elite.json'),dict(summary=out,top=el,compared=[{'frame':v['frame'],'index':v['index'],'mask':v['mask'],**v['exact']} for v in exact]))
    checkpoint('respace_branch',**out)
    return el,out
def main():
    p=ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    t=time.perf_counter()
    if args.prepare or not all((OUT/(k+'.npz')).exists() for k in TGT):prepare()
    cfg=dict(population=1<<POW,generations=G,seeds=SEEDS,parents=TGT,angles=[-5.,0.,5.],positive_mm=.2,old_mm=5.,
        methods=['S','E'],cell_m=CELL,inputs={k:sha(OUT/(k+'.npz')) for k in TGT},criteria=sha(ROOT/'docs/股段正净空.md'),
        shortlisting='best 8 eligible individuals of each generation, then exact full-hull upper envelope for competitive masks')
    writej(OUT/'protocol.json',cfg);checkpoint('respace_plan',sha=sha(OUT/'protocol.json'))
    reports=[];picks={};seen=set()
    with Meter('respace',.4) as mon:
        for k in TGT:
            d=dict(np.load(OUT/(k+'.npz')))
            for branch in ['zero','wide']:
                d['L']=d[branch];s=sc.Scorer(d)
                goal='whole_MPa' if branch=='zero' else 'wide_MPa'
                elites=[]
                for seed in SEEDS:
                    for method in ['S','E']:
                        elite,out=evolve(d,s,k,branch,method,seed,mon)
                        reports.append(out)
                        table(OUT/'branches.csv',reports)
                        if elite:elites.append(elite)
                if not elites:continue
                src=min(elites,key=lambda e:e['exact'][goal])
                if (k,src['mask']) in seen:continue
                seen.add((k,src['mask']))
                mon.stage='full_audit'
                report,q=validate(d,src)
                name='RC'+k[2]+('A' if branch=='zero' else 'B')
                old=readj(IN/'patterns'/(k.split('-')[0]+'.json'))['patterns']
                old['Thigh']=dict(rows=rb.rows_mask(q),pixel_m=float(np.sqrt(rb.AREAS[0]/q.sum())),mirror=True)
                path=IN/'patterns'/(name+'.json')
                writej(path,dict(name=name,patterns=old))
                picks[name]=dict(variant=name,parent=k,source=src,validation=report,branch=branch,sha=sha(path))
                writej(OUT/'selection.json',picks)
                print(name,report,flush=True)
    writej(OUT/'selection.json',picks)
    res=dict(proposals=sum(r['n'] for r in reports),eligible=sum(r['eligible'] for r in reports),
             duration=time.perf_counter()-t,selected=list(picks),protocol=sha(OUT/'protocol.json'),names=sha(OUT/'selection.json'))
    writej(OUT/'summary.json',res);checkpoint('respace_complete',**res);print(res)
if __name__=='__main__':main()