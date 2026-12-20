"""Build the bilingual observability exhibit from verified action and clue records."""
from choose_axis import *
import sys
from pathlib import Path
sys.path.insert(0,str(ROOT/'src/referee'))
from menu import certificate,cases,ACTIONS
def gather():
    collect=SAVE.parent.parent.parent/'referee'
    assert collect==OUT/'object/allocation/axis_choice/referee',collect
    exclude=get(collect/'disc_144.json')['tests']
    assert len(exclude)==13 and all(not a['unresolved'] and not a['pending'] for a in exclude)
    menu=[certificate(r) for r in cases()]
    positive=get(collect/'positive_144.json')['actions']
    bilateral=get(collect/'bilateral_144.json')
    actions={};screen=[]
    for k,spec in ACTIONS.items():
        d,q,lo,hi,r,g=map(float,spec)
        y=get(SAVE/(k+'.json'))['summary']
        a=positive[k]
        assert a['spec']==list(spec) and abs(y['theta_upper']*1e6-a['rotation_deg_upper_micro'])<.01
        assert y['offset']==MOVE and len(bilateral[k])==2 and all(not z['failed'] for z in bilateral[k])
        assert y['delta']==d and y['azimuth']==q and abs(y['clearance_nm']-g*1e6)<1.e-4
        assert float(y.get('squeeze','1.025'))==r
        actions[k]=dict(tilt=d,phi=q,low=lo,high=hi,reserve=r,room=g,steer=turnvector(d,q).tolist(),source=sha(SAVE/(k+'.json')))
        kg=np.unique(np.r_[np.arange(np.ceil(10*lo),np.floor(10*hi)+1)/10,lo,hi])
        # Use the main mechanics implementation as an independent oracle for JS.
        for w in kg:
            b=assess_c(d,q,w,extra=r,cert=True)
            assert b['stop']<60 and b['peak']<1 and b['norm']<360 and b['hull']<1e-11
            V,J,U,C,W=ref()
            stop=float(b['stop']);rot=Rotation.from_rotvec(np.deg2rad(stop)*turnvector(d,q))
            pt=J[0]+rot.apply(V[2][13278]-J[0])+np.array(MOVE)*1.e-9
            screen.append(dict(name=k,kg=w,stop=stop,shoulder=float(b['t0']),elbow=float(b['t']),wrist=float(b['t2']),
                norm=float(b['norm']),x=pt[0],y=pt[1],z=pt[2]))
    dump(SAVE/'browser.csv',screen)
    rows=[]
    for i in (5,6,3,7,8):
        v=menu[i];m=float(v['space_mm'][0]) if i!=5 else 9
        assert float(v['error_kg'][0])<=6 and float(v['error_kg'][1] or 6)>=6
        rows.append(dict(id=v['label'],mm=m,excess=round(float(v['min_squeeze'])*100-100,3),n=v['exact_count'],
          names=[x['name'] for x in v['actions']],cuts=[float(Fraction(x)) for x in v.get('switches_kg',[])]))
    data=dict(shift=(np.array(MOVE)*1.e-9).tolist(),profiles=rows,actions=actions,validation={f.name:sha(f) for f in collect.glob('*.json')})
    (ROOT/'lab/data/cue.js').write_text('window.APX_CUE='+json.dumps(data,allow_nan=False,separators=(',',':'))+';\n',encoding='utf-8')
    print(len(screen),len(actions),rows,flush=True)
if __name__=='__main__':gather()
