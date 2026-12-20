"""CP2n. A one-bit comparator at a fixed unloaded pose."""
from both_panel import *
import fine_movements as fm
from scipy.spatial.transform import Rotation
from itertools import product
WR=BOTH/'wrist'
FROZEN=np.array([[20,20,8,6,4,9],[20,20,20,19,16,15]])+20
CROSS=954.
RADII=[0.,.5,1.,1.1,1.15,1.16,1.17,1.18,1.19,1.2,1.25,1.5,2.,3.,5.,7.5,10.,15.,20.,30.,40.,50.,60.,80.,100.,125.,150.,175.,200.,250.]
POSES=[(16,50,954.,'pilot'),(19,49,941.,'transfer')]
def geometry(percent,delta,angle=16,rotation=50,pilot=False):
    x,y=np.meshgrid(percent,delta,indexing='ij')
    v=fm.position(fm.build_parcel(100,0),0.)[1]
    p,q=fm.geom()[1:3]
    offset=fm.build_parcel(100,0).delta
    if pilot:q=q+offset;offset=offset*0.
    axis=fm.turnvector(angle,320)
    matrix=Rotation.from_rotvec(np.deg2rad(rotation)*axis).as_matrix()
    a=matrix@(p+q);c=matrix@(q/fm.Q-p/fm.P)
    length=-2000*(v[0,1]+(matrix@offset)[1]+a[1]*x/100+c[1]*y)
    return length,dict(offset=offset.tolist(),a=a.tolist(),c=c.tolist(),anchor=v[0].tolist(),p=p.tolist(),q=q.tolist(),axis=axis.tolist(),
                  matrix=matrix.tolist(),slope=-a[1]/c[1]/100,reference=length.tolist())
def pose(percent,delta,arcs,h,t):
    # Validate self weight for every joint using whole-arc bounds and the resultant upper bound.
    y,report=geometry(percent,delta,h,t)
    log=[];frame=arcs[(arcs.az==320)&(arcs.axis==h)].sort_values('index')
    assert len(frame)==y.size
    for i,(s,d) in enumerate(product(percent,delta)):
        r=frame.iloc[i];b=fm.build_parcel(s,d)
        assert r['index']==i and r.stop>=t and r.percent==s and r.delta==d
        V,J,U,C=fm.position(b,0.)
        w=fm.condition(b)[4:];w=w/w.sum()
        v=(C-J[0]).T@w
        am=b.L*(fm.BASEM+b.L**.5-1.)
        support=min(1.,b.L**.75)
        axial=max(np.array([r.roof0,r.roof1,r.roof2])*am/fm.TO)/support
        side=max(axial,np.linalg.norm(v)*fm.G0*am/fm.TO[0]/support)
        axis=fm.turnvector(h,320)
        W=J[2]-J[0];gamma=np.deg2rad(t)
        world=J[0]+W*np.cos(gamma)+np.cross(axis,W)*np.sin(gamma)+axis*(axis@W)*(1-np.cos(gamma))
        distance=-2000*world[1]
        val=y.ravel()[i]
        log.append(dict(index=i,percent=s,exchange=d,distance=distance,formula=val,delta=abs(distance-val),
            activation=axial,resultant=side,stop=r.stop))
    out=pd.DataFrame(log)
    assert out.resultant.max()<.8 and out.delta.max()<1.e-10
    report.update(max_activation=out.activation.max(),max_resultant=out.resultant.max(),distance_error=out.delta.max())
    return y.ravel(),report,out
def compare(x,span,cut,eps,order=FROZEN):
    a,b=[x[:,np.arange(6),row] for row in order]
    low=(span+eps<cut);up=(span-eps>=cut)
    conflicted=~(low|up)
    z=np.where(low[:,None],a,np.where(up[:,None],b,a&b))
    core=a.sum(1);alt=b.sum(1)
    whole=np.where(low,core,np.where(up,alt,np.minimum(core,alt)))
    return dict(threshold=float(cut),radius=float(eps),near=int(low.sum()),ambiguous=int(conflicted.sum()),
          separated=int(up.sum()),each=int(z.sum()),whole=int(whole.sum()))
def threshold(x,span,eps):
    # Cumulative objective for each ordered action pair. Start above the threshold on every build.
    # With a strict < decision, endpoint intersections belong to the larger-value class.
    events=np.r_[span-eps,span+eps]
    values,address=np.unique(events,return_inverse=True)
    n=len(span)
    out=np.zeros((len(values)+1,6),'i4');short=[]
    for k,z in enumerate(x.transpose(1,0,2)):
        # Exact-column deduplication and Pareto screening. Equality is kept only once.
        c=np.packbits(z.T,axis=1)
        _,idx=np.unique(c,return_index=True,axis=0)
        v=z[:,idx].astype('f4')
        a=(v.T@v);b=np.diag(a)
        keep=idx[~((a==b[:,None])&(b[:,None]<b[None,:])).any(1)]
        u=z[:,keep].astype('i2')
        both=(u[:,:,None]*u[:,None,:])
        drop=both-u[:,None,:]
        add=u[:,:,None]-both
        delta=np.zeros((len(values)+1,len(keep),len(keep)),'i2')
        delta[0]=u.sum(0)
        np.add.at(delta,address[:n]+1,drop)
        np.add.at(delta,address[n:]+1,add)
        scores=delta.cumsum(0,dtype='i2')
        assert np.all(scores[-1]==u.sum(0)[:,None])
        r=scores.reshape(len(scores),-1);opt=r.argmax(1)
        out[:,k]=r[np.arange(len(r)),opt]
        short.append(keep[np.stack(np.unravel_index(opt,(len(keep),len(keep))),axis=-1)])
    totals=out.sum(1)
    # Keep a wide interval in ties. Allow both constant responses.
    clear=np.r_[0,np.diff(values),0]
    m=totals.max()
    j=int(np.where(totals==m,clear,-1.).argmax())
    cut=values[0]-1 if not j else values[-1]+1 if j==len(values) else (values[j-1]+values[j])/2
    order=np.stack(short,axis=1)[j].T
    info=compare(x,span,cut,eps,order)
    assert info['each']==m
    return info|dict(decision=' '.join(str(q-20) for q in order.ravel()),thresholds=len(values)+1,
                optimal=int((totals==m).sum()),width=float(clear[j]))
def frozen_test(cube,df,span,ideal,CROSS,kind='original'):
    out=[]
    at=span<CROSS
    for i,g in enumerate(cube):
        x=g.reshape(-1,6,41)
        m=df.iloc[i]
        w=compare(x,span,CROSS,0.)
        y=x[np.argsort(span)]
        q=y.cumsum(0,dtype='i2')
        score=(q.max(2)+(q[-1]-q).max(2)).sum(1)
        best=int(max(score));fixed=w['each']
        calibrated=int(x[at].sum(0).max(1).sum()+x[~at].sum(0).max(1).sum())
        assert int(score[at.sum()-1])==calibrated
        # Exclude the pose if unavailable. The best prior-only strategy is a separate fallback.
        row=dict(kind=kind,condition=i,accessible=int(m.rom>=50.),frozen=fixed,decoder=calibrated,retrained=best,
               joint=ideal[i]['value'],all=int(x.any(-1).sum()),mass=int(x.sum(0).max(-1).sum()))
        assert fixed<=calibrated<=best<=row['joint']<=row['all']
        out.append(row)
    return pd.DataFrame(out)
def test_rule(angle,rotation,CROSS,label):
    WR0=WR/label;WR0.mkdir(exist_ok=True,parents=True)
    b,d,j=panel()
    span,meta,rows=pose(fm.S,fm.D,pd.read_csv(fm.FINE/'arcs.csv'),angle,rotation)
    rows.to_csv(WR0/'readings.csv',index=False)
    x=b[j].reshape(-1,6,41)
    u=get(BOTH/'all.json')
    assert np.all(np.array(u[j]['choices'])==FROZEN)
    a,v=[x[:,np.arange(6),row].sum(-1) for row in FROZEN]
    endpoint=[span[a>v].max(),span[a<v].min()]
    if label=='transfer':assert endpoint[0]<CROSS<endpoint[1]
    pilot_span,_=geometry(fm.S,fm.D,16,50,True)
    if label=='pilot':
        meta['pilot_error']=abs(pilot_span.ravel()-span).max()
        assert compare(x,pilot_span.ravel(),CROSS,0.)['each']==u[j]['value']
    meta.update(near=endpoint[0],far=endpoint[1],radius=max(0.,min(CROSS-endpoint[0],endpoint[1]-CROSS)),tuned=np.ptp(endpoint)/2,
        optimum=u[j]['value'],tie=int((a==v).sum()),below=int((a>v).sum()),above=int((a<v).sum()))
    brief={k:v for k,v in meta.items() if not isinstance(v,list)}
    print(brief,flush=True)
    put(WR0/'metrology.json',meta)
    q=frozen_test(b,d,span,u,CROSS)
    assert q.frozen[j]==u[j]['value']-(2 if label=='pilot' else 0)
    q.to_csv(WR0/'transfer.csv',index=False)
    print(q.groupby('accessible')[['frozen','decoder','retrained','joint','all','mass']].sum(),flush=True)
    data=[]
    for eps in RADII:
        t=threshold(x,span,eps)
        f=compare(x,span,CROSS,eps)
        data.append(dict(**t,frozen=f['each'],whole_frozen=f['whole'],uncertain=f['ambiguous']))
        assert t['each']>=f['each']
    z=pd.DataFrame(data);assert (z.each.diff().dropna()<=0).all()
    print(z.iloc[::4][['radius','each','frozen','whole_frozen','width']].round(3).to_string(index=False),flush=True)
    dump(WR0/'error.csv',data)
def run():
    for args in POSES:test_rule(*args)
if __name__=='__main__':run()
