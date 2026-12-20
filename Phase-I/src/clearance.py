"""Joint search for loading, clearance and materials under the fixed-budget protocol.
Candidate geometry is produced by intersecting 32 exterior and 32 inset half planes.
"""
import robust as rb
from common import *
import path_audit as pa
from scipy.stats import qmc
from scipy.ndimage import label
from monitor import Meter
import cupy as cp
import argparse
OUT=RES/'clearance'
OUT.mkdir(exist_ok=True)
DIR=(np.arange(32)+.5)*np.pi/16
UV=np.ascontiguousarray(np.c_[np.cos(DIR),np.sin(DIR)])
FOUR=np.vstack([v for k in [1,2,3,4] for v in [np.cos(k*DIR),np.sin(k*DIR)]])
SCALE=np.array([.135,.135,.075,.075,.060,.060,.094,.094,.053,.053,.042,.042])
DIMS=15
RULES='ABCD'
SEEDS=[517991,517992]
LIMITS=np.array([rb.orig[0][key] for key in ['width','depth','corner_radius']])*1.3
def radii(x):
    assert x.ndim==2 and x.shape[1]==DIMS
    e=2*x[:,:12]*SCALE-SCALE
    u=35.+x[:,12:13]*7.
    a=u*(1.+e[:,:6]@FOUR[2:])
    b=a-u*(.14+.22*x[:,13:14]+e[:,6:12]@FOUR[:6])
    return np.ascontiguousarray(np.c_[a,b])
def training():
    full=np.load(pa.OUT/'Stan_crossings.npz')['data'].astype('f8')
    # Last frame index 423 = 2.115 s < 2 * 1.05973 s. Reflection for the opposite leg.
    q=full[(full[:,0]<424)&(full[:,2]%3==0)&(full[:,10]>0)].copy()
    q[q[:,2]==3,4]*=-1
    p=q[:,[3,4,8]]
    p=p[np.linalg.norm(p[:,:2],axis=1)<.160]
    assert np.all(np.isfinite(p))
    z=np.load(rb.RB/'NR30_grid.npz')
    # Ordered non-dominated allocations. Higher femoral area, lower maximum of both distal stresses.
    cost=z['score'][:,1:].max(1)
    order=np.lexsort((cost,-z['area'][:,0]))
    keep=order[cost[order]<np.r_[np.inf,np.minimum.accumulate(cost[order])[:-1]]-1.e-10]
    mask=cost[keep]<=135.
    assert not np.any(cost[keep][~mask]<135.)
    keep=keep[mask]
    a=z['area'][keep]
    assert abs((a-1)@rb.BUD).max()<1.e-8 and ((a-1)@rb.PR<=1.e-10).all()
    return dict(xy=np.ascontiguousarray(p),area=a,distal=cost[keep],idx=keep,ix=z['ix'][keep,1:],
        L=np.ascontiguousarray(np.load(rb.RB/'clouds.npz')['nominal0']))
def allocation(d,x):return np.minimum(len(d['area'])-1,np.floor(x[:,14]*len(d['area'])).astype('i4'))
class Scorer:
    def __init__(self,d):
        self.d=d
        self.ker=cp.RawKernel((ROOT/'src/clearance.cu').read_text('utf8'),'design',options=('--std=c++17','--fmad=false'))
        self.client=[cp.asarray(UV),cp.asarray(d['L']),cp.asarray(d['xy'])]
        self.ker.compile()
    def score(self,x):
        r=radii(x)
        a=allocation(self.d,x)
        A=self.d['area'][a,0]*rb.AREAS[0]
        v=cp.empty((len(x),16),'f8')
        uv,L,xy=self.client
        self.ker((len(x),),(128,),(uv,cp.asarray(r),cp.asarray(A),L,np.int32(len(L)),xy,np.int32(len(xy)),v))
        out=v.get()
        assert np.isfinite(out).all()
        return np.c_[out,self.d['distal'][a],a]
def structure(x):
    """Independent direct 128 x 128 point test in Python."""
    r=radii(x[None,:])[0];y,u=np.mgrid[:128,:128]
    test=(np.c_[u.ravel(),y.ravel()]-63.5)@UV.T
    outer=(test<=r[:32]).all(1)
    inner=(test<=r[32:]).all(1)
    assert (inner<=outer).all()
    q=(outer&~inner).reshape(128,128)
    return q,float(min(r[:32]-r[32:])-np.sqrt(2.))
def verify(d,x,stat,detail=False):
    i=int(stat[17]);q,wall=structure(x)
    dx=np.sqrt(rb.AREAS[0]*d['area'][i,0]/q.sum())
    y,u=np.where(q)
    board=q,np.array([dx,dx]),np.array([u.mean()+.5,y.mean()+.5])
    pts,ref=rb.describe(q,dx)
    if detail:
        assert label(q)[1]==1 and label(~q)[1]==2
        assert wall*dx>=.015
    G=np.c_[np.ones(len(pts)),pts[:,1],-pts[:,0]]
    b=np.linalg.solve(G.T@G*(dx*dx),G.T)
    L=d['L']
    peak=max(abs(L[k:k+256]@b).max() for k in range(0,len(L),256))*1.e-6
    z=d['xy'];m=-pa.sd(board,z[:,:2])
    v=np.array([len(y),dx,u.mean(),y.mean(),np.sum((u-u.mean())**2),np.sum((y-y.mean())**2),np.sum((u-u.mean())*(y-y.mean())),
        wall*dx,ref['width'],ref['depth'],ref['corner_radius'],peak,m[z[:,2]>.005].max(),m[z[:,2]>0].max(),
        (m+z[:,2])[z[:,2]<=0].max(),m[z[:,2]<=0].max()])
    e=np.abs(v-stat[:16])
    assert np.allclose(v,stat[:16],rtol=1.e-10,atol=1.e-9),(v,stat,e)
    if detail:return q,ref,dx,v,e
    return e
def loss(z):
    geom=np.maximum(0.,(.015-z[:,7])*1000)+np.maximum(z[:,8:11]-LIMITS,0.).sum(1)*1000
    perf=np.maximum(z[:,11],z[:,16])
    terms=np.stack([np.zeros(len(z)),z[:,12],z[:,13],np.maximum(z[:,13],z[:,14]-.005)],1)
    return perf,geom[:,None]+np.maximum(0.,terms)*1000.
def pilot():
    t=time.perf_counter()
    d=training();print('N training points, loads, budgets:',len(d['xy']),len(d['L']),len(d['area']))
    a=Scorer(d)
    x=qmc.Sobol(DIMS,seed=SEEDS[0]).random_base2(13)
    print('compiled',time.perf_counter()-t)
    t=time.perf_counter();z=a.score(x)
    print('GPU time',time.perf_counter()-t)
    b,c=loss(z)
    picks=[]
    for j in range(4):
        i=np.lexsort((b,c[:,j]))[0];picks.append(i)
        print(RULES[j],np.sum(c[:,j]==0),i,b[i],c[i,j],z[i])
    picks.extend(np.where(c[:,0]==0)[0][:4])
    print('independent',np.max([verify(d,x[k],z[k]) for k in picks],axis=0))


def evolve(rng,g,N,H,G,C,P):
    ids=[];n=N//4
    for j in range(4):
        # Two parent banks, hard feasibility and a soft tradeoff. Same total trial budget.
        rank=np.lexsort((C,P[:,j]))[:n//12]
        soft=np.argsort(C+P[:,j]*(1.2+.18*g))[:n//9]
        bank=np.r_[rank,rank,soft]
        ids.append(bank[rng.integers(0,len(bank),(n,3))])
    ids=np.vstack(ids)
    alpha=rng.uniform(.04,.67,(N,1))
    noise=rng.normal(size=(N,DIMS))*rng.choice([.20,.5,1.,1.6],(N,1))*(.133*(.91**g)+.009)
    x=G[ids[:,0]]+(G[ids[:,1]]-G[ids[:,2]])*alpha+noise
    x=np.where(rng.random(x.shape)<.016,rng.random(x.shape),x)
    x=1-np.abs((x%2.)-1)
    # A small common injection prevents a frozen subpopulation.
    new=rng.random(N)<.04
    ids[new]=-1;x[new]=rng.random((new.sum(),DIMS))
    return x,np.where(ids>=0,H[ids],-1)
def card(name,d,x,z,source,rules):
    q,ref,dx,v,e=verify(d,x,z,True)
    i=int(z[17]);area=d['area'][i]
    xx=rb.X0.copy();xx[19:22]=area
    t=readtab(rb.RB/'templates.csv')
    xx[28:30]=[float(t[k]['aspect']) for k in d['ix'][i]]
    score=rb.evaluate(xx,detail=True)
    assert abs((xx[19:22]-1)@rb.BUD)<1e-8 and score['feasible']>=1-1.e-9
    b=np.sqrt(rb.AREAS[0]/q.sum())
    defn=dict(rows=rb.rows_mask(q),pixel_m=b,mirror=True,description='32 half-spaces. Fixed material. Mirror left in local y.')
    path=rb.PAT/(name+'.json')
    writej(path,dict(name=name,patterns={'Thigh':defn}))
    return dict(name=name,source=source,rules=rules,genes=x,template=defn['description'],sha=sha(path),a=xx,budget=area,
        ledge=rb.BUD@area,prism_change=100*((area-1)@rb.PR)/sum(rb.PR),distal_ledger_index=d['idx'][i],
        distal_template=d['ix'][i],section=ref,min_wall_mm=1000*v[7],femur_MPa=v[11],distal_MPa=z[16],
        train_MPa=max(v[11],z[16]),entry_mm=v[12]*1e3,entry_all_mm=v[13]*1e3,old_delta_mm=v[14]*1e3,
        independent_err_m=e[12:].max(),independent_err_MPa=e[11])
def run(d,s,h,generations=32,power=14):
    import moocore
    N=1<<power
    root=OUT/'samples'
    root.mkdir(exist_ok=True)
    winners={};rows=[];shortlist=[];ns=0;tot=0.;front=[]
    for m,seed in enumerate(SEEDS,1):
        for strategy in ['R','E']:
            tag=f'{strategy}{m}'
            h.stage=tag
            seq=qmc.Sobol(d=DIMS,seed=seed,scramble=True);rng=np.random.default_rng(seed)
            t=time.perf_counter();xbank=[];zbank=[]
            for g in range(generations):
                if strategy=='R' or g==0:
                    x=seq.random(N)
                    parents=np.full((N,3),-1,dtype='i4')
                else:x,parents=evolve(rng,g,N,H,G,C,P)
                # Save exact genomes on a 16 bit lattice, score in FP64, keep FP64 finalists.
                genes=np.rint(x*65535.).astype('u2');x=genes/65535.
                t1=time.perf_counter();z=s.score(x);tot+=time.perf_counter()-t1
                b,c=loss(z);ns+=len(z)
                if strategy=='E':
                    if g==0:
                        assert np.array_equal(genes,np.load(root/f'R{m}_00.npz')['genes'])
                        H=np.arange(N);G=x;C=b;P=c
                    else:
                        H=np.r_[H,np.arange(N)+g*N];G=np.vstack([G,x]);C=np.r_[C,b];P=np.vstack([P,c])
                    keep=[]
                    for j in range(4):
                        keep.extend(np.lexsort((C,P[:,j]))[:N//5])
                        keep.extend(np.argsort(C+P[:,j]*(1.2+.18*g))[:N//5])
                    keep=np.unique(keep)
                    H,G,C,P=H[keep],G[keep],C[keep],P[keep]
                xbank.append(genes);zbank.append(z)
                np.savez_compressed(root/f'{tag}_{g:02d}.npz',genes=genes,parents=parents.astype('<i4'),scores=z[:,[7,8,9,10,11,12,13,14,15,16]].astype('<f4'))
                row=dict(tag=tag,seed=seed,generation=g,n=N)
                for j,key in enumerate(RULES):
                    ok=c[:,j]==0.
                    row[key+'_valid']=ok.sum()
                    row[key+'_best']=float(b[ok].min()) if ok.any() else ''
                rows.append(row)
                if g%8==7:
                    table(OUT/'history.csv',rows)
                    print(tag,g,round(time.perf_counter()-t,2),[round(float(row[q+'_best'] or 999.),3) for q in RULES],flush=True)
            X=np.vstack(xbank);Z=np.vstack(zbank);R,P=loss(Z)
            ok=P[:,0]==0.
            subset=np.where(ok)[0];vv=Z[subset]
            sel=moocore.is_nondominated(np.c_[R[subset],vv[:,12],vv[:,13],vv[:,14]])
            ids=subset[sel]
            np.savez_compressed(OUT/f'{tag}_front.npz',row=ids,genes=X[ids],scores=Z[ids])
            front.append(dict(tag=tag,seed=seed,proposals=len(X),unique_genomes=len(np.unique(X.view('V30'))),hard_eligible=len(subset),nondominated=len(ids)))
            for j,rule in enumerate(RULES):
                i=int(np.lexsort((R,P[:,j]))[0])
                ix=P[:,j]==0
                source=dict(tag=tag,seed=seed,generation=i//N,n=i%N,id=int(i),n_ok=ix.sum(),violation_mm=P[i,j])
                e=verify(d,X[i]/65535.,Z[i])
                shortlist.append(dict(**source,rule=rule,train=R[i],femur=Z[i,11],distal=Z[i,16],entry_mm=1000*Z[i,12],entry_all_mm=1000*Z[i,13],
                    original_worse_mm=1000*Z[i,14],error_MPa=e[11],error_m=e[12:].max()))
                if not ix[i]:continue
                if rule not in winners or R[i]<winners[rule][0]:
                    winners[rule]=(R[i],source,X[i]/65535.,Z[i])
            table(OUT/'arms.csv',front);table(OUT/'shortlist.csv',shortlist)
            checkpoint('clearance_arm',**front[-1],seconds=time.perf_counter()-t)
    groups={}
    for r,(_,u,x,z) in winners.items():
        kk=x.tobytes()
        if kk not in groups:groups[kk]=[u,x,z,'']
        groups[kk][-1]+=r
    plans={}
    for u,x,z,rs in groups.values():
        name='SC'+rs
        plans[name]=card(name,d,x,z,u,rs)
    writej(OUT/'plans.json',plans)
    table(OUT/'winners.csv',[{k:v for k,v in r.items() if np.isscalar(v) and k not in ('template','sha')} for r in plans.values()])
    return dict(total=ns,seconds_score=tot,winners=list(plans),distinct_upper=ns-2*N,fp64_check_max_MPa=max(r['error_MPa'] for r in shortlist),
        fp64_check_max_m=max(r['error_m'] for r in shortlist))
def main():
    t=time.perf_counter()
    with Meter('clearance',.12) as h:
        h.stage='compile'
        d=training()
        cfg=dict(SEEDS=SEEDS,proposals_per_arm=524288,subpopulations=list(RULES),paths=len(d['xy']),training_loads=len(d['L']),
            extrema={'support':LIMITS,'pixels':128,'min_wall':.015},n_areas=len(d['idx']),source=sha(ROOT/'docs/肌路约束优化.md'),cuda=sha(ROOT/'src/clearance.cu'))
        writej(OUT/'protocol.json',cfg)
        checkpoint('clearance_start',**cfg)
        np.savez_compressed(OUT/'inputs.npz',**d)
        summary=run(d,Scorer(d),h)
    summary['seconds']=time.perf_counter()-t
    writej(OUT/'summary.json',summary);checkpoint('clearance',**summary);print(summary)
if __name__=='__main__':main()
