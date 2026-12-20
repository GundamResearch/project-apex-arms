"""Fixed geometry for the buffered H30, G31 and transferred X31, Z31."""
from search31 import *
from air30 import AIR
from map27 import fixed27,map27
from annulus23 import *
NAMES31={'H30':(0,1.60,1.20,5),'G31':(0,1.60,1.20,10),'X31':(38,1.60,1.35,1),'Z31':(50,1.60,1.35,1)}
def remap31(task):
    label,j=task
    kg,ct,cs,g=NAMES31[label]
    cap=ct if j==5 else cs
    if label=='H30':
        rows=[r for r in csvin('30_sweep.csv')if int(r['j'])==j and float(r['cap'])==cap and float(r['tube'])==g and int(r['valid'])]
        row=min(rows,key=lambda r:(float(r['rho']),r['id']))
        directory=AIR
    else:
        rows=[r for r in csvin('31_sweep.csv' if kg<=38 else'31b_sweep.csv')
               if int(r['j'])==j and float(r['cap'])==cap and int(r['kg'])==kg and int(r['min_gap'])==g and int(r['valid'])]
        row=min(rows,key=lambda r:(float(r['peak']),r['id']))
        directory=COUPLED
    uid=row['id'];f=custom(j,int(row['kind']),kg)
    x=np.array(jread(directory/(uid+'.json'))['info']['x'])
    sec=f.curves(x);K=896;n=1536;sample=16384
    meas=[harmonics(pair,n,sample)for pair in sec]
    maps=[encode(r,z,K)for r,z,_ in meas]
    center=props(sec[0])[1]
    spec=dict(areas=[int(v)for v in f.a]if kg==0 else f.a,maps=maps,center=ic(center) if j==3 else[0,0])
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
    assert max(delta)<.03 and guard>g and support<cap and geo['radius_min_mm']>10. and geo['min_wall_mm']>15.1
    if j==3:assert geo['gap_mm']>5.1
    assert v['delta_J']<1.e-7 and v['delta_tau']<2.e-5
    if label!='H30':
        F2=custom(j,int(row['kind']),kg,2)
        W=loads31(j,min(kg,38))
        P=SixDuty(F2,W,step=1.)
        assert abs(P.duty(F2.evaluate(x))[0].max()-float(row['peak']))<1e-5
    return label,j,spec,out

def build31():
    specs={};rows=[]
    with ProcessPoolExecutor(max_workers=6)as pool:
        for b,j,spec,out in pool.map(remap31,itertools.product(NAMES31,(5,3))):
            specs[b+'_'+REGIONS[j]]=spec
            rows.append(dict(body=b,**out))
    payload=dict(format='APEX Laurent annulus / v1',scale=SCALE,coordinates='mm',sections=specs)
    p=OUT/'31_contours.json'
    if p.exists():assert jread(p)==payload
    else:djson(p,payload)
    csvout('31_maps.csv',rows)
    print(sha(p),flush=True)
@lru_cache(None)
def map31(body,j):
    if body in NAMES31:return jread('31_contours.json')['sections'][body+'_'+REGIONS[j]]
    return map27(body,j)
@lru_cache(None)
def fixed31(body,j,n=4096):
    return tofield(map31(body,j),n)
if __name__=='__main__':build31()
