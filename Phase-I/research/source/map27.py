"""Transfer the selected loading-specific shapes to independent Laurent maps."""
from sweep27 import *
import sys
from annulus23 import *
NAMES27={'D27':(0,1.35,1.20),'W27':(0,1.60,1.20),'E27':(38,1.35,1.20),'F27':(38,1.60,1.20)}
def row27(j,kg,cap):
    return next(q for q in csvin('27_frontier.csv') if int(q['j'])==j and float(q['cap'])==cap and int(q['kg'])==kg)
def remap27(j,kg,cap):
    row=row27(j,kg,cap)
    uid=row['id'];f=custom(j,int(row['kind']),kg)
    x=np.array(jread(TR/(uid+'.json'))['info']['x'])
    sec=f.curves(x);K=896;n=1536;sample=16384
    meas=[harmonics(pair,n,sample)for pair in sec]
    maps=[encode(r,z,K)for r,z,_ in meas]
    center=props(sec[0])[1]
    spec=dict(areas=f.a,maps=maps,center=ic(center) if j==3 else[0,0])
    new=decode(spec)
    delta=[];star=[];guard=math.inf
    for p,(_,t,_)in zip(new,meas):
        v=[q.grid(sample,1)for q in ccw(p)]
        delta.append(max(abs(a-z).max()for (a,_),z in zip(v,t)))
        o=p[0].c[K]
        star.append(min(np.min(cross(a-o,d)/abs(a-o)**2)for a,d in v))
        z=v[0][0]
        w=rawpoints(j)
        norm=np.interp(np.angle(w-o),np.angle(z-o),abs(z-o),period=2*np.pi)
        assert (abs(w-o)-norm).min()>1.
        guard=min(guard,cKDTree(xy(w)).query(xy(z))[0].min()-sum(abs(p[0].k*p[0].c))*np.pi/sample)
        assert abs(z.real).max()<220. and abs(z.imag).max()<220.
    assert min(star)>0.,star
    A,c,I=props(flat(new))
    assert abs(A-f.A)<1e-6 and abs(c)<1e-8
    a=tofield(spec);geo=audit(new)
    support=max((xy(p[0].grid(16384,0)[0])@envelope(j).T).max()for p in new)
    gross=sum(p[0].geometry()[0]for p in new)/sum(polygon(q[0])[0]for q in outlines('S',j))
    v=validation(spec,h=.86)
    out=dict(source=uid,kg=kg,cap=cap,region=REGIONS[j],ledger=KREF[j]*amount(j,kg),support=support,gross=gross,guard=guard,
           J=a['J'],order=K,max_error=max(delta),star=min(star),bem_J=v['delta_J'],bem_shear=v['delta_tau'],**geo)
    print(uid,geo['radius_min_mm'],'support %.4f, gross %.4f, gap %.3f, wall %.3f, maps %.4g mm, validation %.3g / %.3g'%(
      support,gross,guard,geo['min_wall_mm'],max(delta),v['delta_J'],v['delta_tau']),flush=True)
    assert max(delta)<.03 and guard>1 and support<cap and geo['radius_min_mm']>10. and geo['min_wall_mm']>15.1
    if j==3:assert geo['gap_mm']>5.1
    assert v['delta_J']<1.e-7 and v['delta_tau']<2.e-5
    return spec,out
def build27():
    tmp={};specs={};rows=[]
    for b,(kg,ct,cs)in NAMES27.items():
        for j,c in ((5,ct),(3,cs)):
            tag=(j,kg,c)
            if tag not in tmp:tmp[tag]=remap27(*tag)
            spec,row=tmp[tag]
            specs[b+'_'+REGIONS[j]]=spec
            rows.append(dict(body=b,**row))
    payload=dict(format='APEX Laurent annulus / v1',scale=SCALE,coordinates='mm',sections=specs)
    p=OUT/'27_contours.json'
    if p.exists():assert jread(p)==payload
    else:djson(p,payload)
    csvout('27_maps.csv',rows)
    print(sha(p))
@lru_cache(None)
def map27(body,j):
    if body in NAMES27:return jread('27_contours.json')['sections'][body+'_'+REGIONS[j]]
    if body in ('T25','R25'):return jread('25_contours.json')['sections'][body+'_'+REGIONS[j]]
    return spec23(body,j)
@lru_cache(None)
def fixed27(body,j,n=4096):
    return tofield(map27(body,j),n)
if __name__=='__main__':build27()
