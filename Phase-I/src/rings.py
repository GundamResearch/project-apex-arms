"""Supplemental equal-area family. Optimized on two S4 cycles only.
This is an idealized structural hypothesis: a shared single lumen changes shank/tarsus topology.
"""
from dual import *
from scipy.ndimage import label, binary_fill_holes
from section_patch import bitmap
RD=RES/'rings';PAT=IN/'patterns'
KEYS=['Thigh','Shank','Tarsus']
def source(k):
    j=GS.find("JOINT[@ID='"+BONES[k]+"']")
    p,da,c=bitmap(j)
    nx,ny=map(int,j.get('StressBitmapDimensions').split())
    a=np.fromiter((int(i) for i in j.get('StressBitmap') if i in '01'),int).reshape(ny,nx)[::-1]
    return a.astype(bool),np.sqrt(da)
def describe(a,dx):
    y,x=np.where(a)
    points=np.c_[x-x.mean(),y-y.mean()]*dx
    span=np.ptp(points,axis=0)+dx
    edge=np.linalg.norm(abs(points)+dx*.5,axis=1).max()
    G=np.c_[np.ones(len(points)),points[:,1],-points[:,0]]
    B=np.linalg.solve(G.T@G*(dx**2),G[ConvexHull(points).vertices].T)
    worst=np.linalg.norm(B[1:],axis=0).max()
    I=np.linalg.eigvalsh(points.T@points*dx**2)
    return points,dict(width=span[0],depth=span[1],corner_radius=edge,area=len(x)*dx*dx,Iweak=I[0],Istrong=I[1],
        pure_bending_max=worst,components=label(a)[1],lumina=label(~a)[1]-1)
def rows_mask(mask):
    return [''.join('1' if v else '0' for v in row) for row in mask[::-1]]
def decode(d):
    a=np.array([list(row) for row in d['rows']])[::-1]=='1'
    return a,float(d['pixel_m'])
def design(k):
    base,pitch=source(k)
    left,leftpitch=source(k+3)
    n=int(base.sum());assert n==left.sum() and leftpitch==pitch
    X,orig=describe(base,pitch)
    Q=round(n/4)
    dx=pitch*np.sqrt(n/(4*Q))
    # Rotationally symmetric about both principal axes. The full grid has a dark margin.
    W,H=orig['width'],orig['depth']
    raw=[loadset(m)[j] for m in MODES for j in (k,k+3)]
    L=np.vstack(raw);Z=np.concatenate([L,-L])
    L=Z[ConvexHull(Z).vertices]
    def maximum(pts,d):
        B=np.c_[np.ones(len(pts)),pts[:,1],-pts[:,0]]
        coeff=np.linalg.solve(B.T@B*d*d,B[ConvexHull(pts).vertices].T)
        return np.max(L@coeff)*1.e-6
    # The two original outlines are mirrored. Match each reference load to its own side.
    refmax=max(np.max(np.abs(independent_section(np.array(REFS[BONES[j]]['xy']),pitch**2,loadset(m)[j])))*1e-6 for m in MODES for j in (k,k+3))
    # Approximate a superelliptic annulus: rasterize its outer contour, then retain Q
    # outermost material cells per quadrant. The loading is not used for individual pixels.
    archive=[];seen=set();kept={}
    for u in range(int(.70*W/(2*dx)),int(np.ceil(1.12*W/(2*dx)))+2):
        for v in range(int(.70*H/(2*dx)),int(np.ceil(1.12*H/(2*dx)))+2):
            if (2*u*dx>1.12*W+1.e-12) or (2*v*dx>1.12*H+1.e-12):continue
            y,x=np.mgrid[:v,:u]
            for power in np.round(np.arange(1.6,3.61,.1),2):
                r=((x+.5)/u)**power+((y+.5)/v)**power
                inside=np.flatnonzero(r.ravel()<=1.)
                if len(inside)<Q+12:continue
                pick=inside[np.argsort(r.ravel()[inside],kind='stable')[-Q:]]
                quadrant=np.zeros_like(r,bool);quadrant.flat[pick]=True
                rho=np.min(r.ravel()[pick])**(1/power)
                # Conservative continuous homothetic-shell thickness (a contained disk).
                thick=(1-rho)*min(u,v)*dx*min(1.,2**(.5-1/power))
                if thick<.015:continue
                upper=np.hstack([quadrant[:,::-1],quadrant])
                arr=np.pad(np.vstack([upper[::-1],upper]),2)
                token=(arr.shape,arr.tobytes())
                if token in seen:continue
                seen.add(token)
                pts,stats=describe(arr,dx)
                if stats['components']!=1 or stats['lumina']!=1:continue
                if stats['corner_radius']>1.12*orig['corner_radius']+1.e-12:continue
                assert len(pts)==4*Q and abs(stats['area']-orig['area'])<1.e-12
                val=maximum(pts,dx)
                factor=max(stats['width']/W,stats['depth']/H,stats['corner_radius']/orig['corner_radius'])
                rec=dict(ix=len(archive),u=u,v=v,exponent=power,wall_bound=thick,training_MPa=val,
                         max_dimension_ratio=factor,relative_bending=stats['pure_bending_max']/orig['pure_bending_max'],**stats)
                archive.append(rec)
                for name,limit in [('same_box',1.0),('wide_box',1.12)]:
                    if factor>limit+1.e-12:continue
                    # No increase in worst-direction pure bending unit stress by more than 5%.
                    if rec['relative_bending']>1.05:continue
                    if name not in kept or val<kept[name]['summary']['training_MPa']:
                        kept[name]=dict(summary=rec,rows=rows_mask(arr),pixel_m=dx)
    table(RD/(KEYS[k]+'_grid.csv'),archive)
    report=dict(reference=orig,original_peak=refmax,n_grid=len(archive),winners={n:d['summary'] for n,d in kept.items()})
    print(KEYS[k],len(archive),'ref',round(refmax,4),[(n,round(d['summary']['training_MPa'],3),d['summary']['u'],d['summary']['v']) for n,d in kept.items()],flush=True)
    assert len(kept)==2
    return report,kept
def select():
    RD.mkdir(exist_ok=True);PAT.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    reports={};by_case={}
    with Meter('ring_search') as mon:
        for i,key in enumerate(KEYS):
            mon.stage=key
            reports[key],kept=design(i)
            for n,d in kept.items():by_case.setdefault(n,{})[key]=d
    # Keep the original shank topology where possible as a narrower intervention.
    by_case['hybrid']={k:d for k,d in by_case['wide_box'].items() if k!='Shank'}
    by_case['femur']={'Thigh':by_case['wide_box']['Thigh']}
    for n,p in by_case.items():
        writej(PAT/(n+'.json'),dict(name=n,patterns=p))
    writej(RD/'design.json',dict(report=reports,names=list(by_case),wall_s=time.perf_counter()-t,grid=sum(d['n_grid'] for d in reports.values())))
    checkpoint('ring-design',counts={k:v['n_grid'] for k,v in reports.items()})
def get_masks(name):
    patterns={} if name=='control' else readj(PAT/(name+'.json'))['patterns']
    return [decode(patterns[KEYS[j%3]]) if KEYS[j%3] in patterns else source(j) for j in range(6)]
def project(name,loads):
    projected=[]
    for (mask,dx),L in zip(get_masks(name),loads):
        P,meta=describe(mask,dx)
        projected.append(abs(independent_section(P,dx*dx,L)).max(axis=1)*1.e-6)
    return np.stack(projected,axis=1)
def verify():
    r=readj(RD/'design.json');rows=[];trace={}
    for name in ['control']+r['names']:
        for m in MODES:
            for code in ['4','5']:
                V=project(name,loadset(m,code,'all'))
                trace[f'{name}_{m}_{code}']=V
                for window,S in [('train',V[:TRAIN_N]),('late',V[TRAIN_N:]),('all',V)] if code=='4' else [('all',V)]:
                    t,j=np.unravel_index(S.argmax(),S.shape)
                    row=dict(name=name,mode=m,code=code,window=window,limiting=BONES[j],peak=S.max(),time=(t+1+(TRAIN_N if window=='late' else 0))*1.e-4,**dict(zip(BONES,S.max(0))))
                    rows.append(row)
                    if window=='all':print(name,m,code,round(row['peak'],3),row['limiting'],flush=True)
    table(RD/'direct.csv',rows);np.savez_compressed(RD/'normal_stress.npz',**trace)
    for name in ['control','same_box','wide_box']:
        for i,key in enumerate(KEYS):
            check=max(max(v[BONES[i]],v[BONES[i+3]]) for v in rows if v['name']==name and v['window']=='train')
            limit=r['report'][key]['original_peak'] if name=='control' else r['report'][key]['winners'][name]['training_MPa']
            assert abs(check-limit)<1e-6
if __name__=='__main__':
    if '--reuse' not in sys.argv:select()
    verify()
