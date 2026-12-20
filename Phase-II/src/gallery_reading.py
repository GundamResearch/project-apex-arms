"""CO6. Reconstruct five motions using the exact hypotheses in the one-reading panel."""
import gallery_motion as gm
from choose_axis import *
import sys
from pathlib import Path
sys.path.insert(0,str(ROOT/'src/referee'))
from menu import certificate,cases,ACTIONS
READINGS=[('light',30,30),('bridge',62.5,68.5),('connector',67.5,73.5),('heavy',68,74),('heavy',80,74)]
def trial(a,k,s):
    d,q,m,h,force,gap=map(float,ACTIONS[a])
    assert m<=k<=h and abs(s-k)<=6 and force==1.025
    u=turnvector(d,q)
    b=assess_c(d,q,k,extra=force,cert=True)
    assert b['stop']<60. and b['hull']==0
    v,j,x,c,w=ref()
    o=j[0];r=gm.radius(k)
    pt=o+Rotation.from_rotvec(u*np.deg2rad(float(b['stop']))).apply(v[2][13278]-o)
    g=np.deg2rad(2.)
    n=np.array([0.,np.cos(g),-np.sin(g)])
    z=.5*k*G0;y=force*z*(n[1]-n[2])/(n[1]+n[2])
    offset=.49*pt[1]*np.tan(g)
    assert abs(pt[1]+r/np.hypot(1.,.7*np.tan(g)))<1.e-13
    row=get(SAVE/(a+'.json'))['summary']
    assert row['clearance_nm']>=10**7 and row['offset']==MOVE
    base=dict(id=f'{a}_{int(10*k)}',action=a,tilt=d,step=0.,extra=0.,wrist=0.,azimuth=q,axis=u.tolist(),
      provenance='CO6',kg=k,cue=s,sign=-1,center=[pt[0],0.,pt[2]+offset],stop=float(b['stop']),sourcepoint=pt.tolist(),
      normal=n.tolist(),offset=offset,squeeze=y,torque=[float(b[x]) for x in ['t0','t','t2']],shoulder_total=float(b['norm']),
      source=sha(SAVE/(a+'.json')))
    info,arrays=gm.make(base,(None,None,None))
    shift=np.array(MOVE)/1e9
    # Translation is shared by O, loaded arm and target. Fixed skeleton stays in place.
    for field in ('center','sourcepoint','xyz','com','endpoint'):
        info[field]=(np.asarray(info[field])+shift).tolist()
    arrays['transforms'][:,:,:,3]+=shift
    arrays['height']+=shift
    arrays['trace'][:,2:5]+=shift
    arrays['link']+=shift
    info.update(end=arrays['transforms'][-1].tolist(),path=arrays['trace'].round(12).tolist(),move=shift.tolist())
    return info,arrays
def make():
    cut=certificate(cases()[3])
    out=[];archive={}
    refcheck=pd.read_csv(SAVE/'browser.csv')
    for t in READINGS:
        a,x=trial(*t);out.append(a)
        index=sum(Fraction(z)<Fraction(str(t[2])) for z in cut['switches_kg'])
        assert cut['actions'][index]['name']==t[0]
        row=refcheck[(refcheck.name==t[0])&(refcheck.kg==t[1])].iloc[0]
        np.testing.assert_allclose(a['endpoint'],row[['x','y','z']].values.astype(float),rtol=0,atol=1.e-12)
        np.testing.assert_allclose(a['endpoint'],x['trace'][-1,2:5],rtol=0,atol=1.e-12)
        for n,b in x.items():archive[a['id']+'_'+n]=b
        print(a['id'],a['stop'],a['torque'][1],a['endpoint'])
    np.savez_compressed(gm.ENGINE/'reading.npz',**archive)
    put(gm.ENGINE/'reading.json',dict(cases=out,columns=gm.PATH,menu=cut,sha=sha(gm.ENGINE/'reading.npz')))
if __name__=='__main__':make()
