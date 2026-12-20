"""CO8. Contact-angle policy and comparison table for the offline laboratory."""
from choose_axis import *
from io_apex import OUT
from scipy.spatial.transform import Rotation
MECH=OUT/'object/allocation/axis_choice'
T=MECH/'apposition/precision'
def policy():
    q=get(MECH/'observation/sensor_224.json')['alert']
    assert q['angle']=='929/20' and q['sufficient_error']=='1/4'
    assert q['probe_N']==45
    inputs={}
    for b in [136,192]:
        z=get(T/f'touch_{b}.json')
        assert z['probed'][0]['ndeg_min']>46700000000 and z['probed'][1]['ndeg_max']<46200000000
        inputs[f'touch_{b}']=sha(T/f'touch_{b}.json')
    a={}
    for key,f in [('probe','partial_steady'),('keep','control_small'),('swap','control_large')]:
        u=get(T/(f+'_192.json'))
        assert u['complete'] and u['half_deg']=='1/10'
        assert u['gap_nm']==10000000 and u['force']=='1.025'
        d,q=map(lambda v:float(Fraction(u[v])),['d','q'])
        steer=[turnvector(d+j/100.,q).tolist() for j in range(-10,11)]
        a[key]=dict(tilt=d,q=q,low=float(Fraction(u['low'])),high=float(Fraction(u['high'])),steer=steer)
        inputs[f]=sha(T/(f+'_192.json'))
    return dict(sources=inputs,angle=46.45,error=.25,radius=.10,probeN=45.,actions=a)
def comparison(y):
    v,J,U,C,W=ref()
    weight=W[:,None]*[0.,0.,G0]
    data=[]
    for name,item in y['actions'].items():
        for delta in [-10,0,10]:
            d=item['tilt']+delta/100
            a=turnvector(d,item['q'])
            for m in np.arange(item['low']*10,item['high']*10+1)/10.:
                b=assess_c(d,item['q'],m,extra=1.025)
                assert b['stop']<60
                rot=Rotation.from_rotvec(a*np.deg2rad(float(b['stop'])))
                p=J[0]+rot.apply(v[2][13278]-J[0])
                force=np.array([0.,45.,0.]) if name=='probe' else np.array([0.,m*G0*.5*1.025*np.tan(np.deg2rad(47)),m*G0*.5])
                axes=rot.apply(U);axes[0]=-a
                moments=[]
                for j in range(3):
                    own=rot.apply(((C[j:]-J[j])*W[j:,None]).sum(0))
                    z=np.cross(rot.apply(v[2][13278]-J[j]),force)+np.cross(own,[0.,0.,G0])
                    if not j:total=np.linalg.norm(z)
                    moments.append(axes[j]@z)
                tip=p+np.array(MOVE)*1e-9
                assert total<360 and np.all(np.abs(moments)<[360,189,54])
                data.append(dict(name=name,kg=m,delta=delta,stop=b['stop'].item(),shoulder=moments[0],elbow=moments[1],
                            wrist=moments[2],norm=total,x=tip[0],y=tip[1],z=tip[2],support=m*G0 if name=='probe' else 0.))
    dump(T/'browser.csv',data)
    return len(data)
def main():
    q=policy();n=comparison(q)
    (ROOT/'lab/data/sense.js').write_text('window.APX_SENSE='+json.dumps(q,separators=(',',':'),allow_nan=False)+';\n',encoding='utf8')
    print(n,'angles, loads, torques and supports',flush=True)
if __name__=='__main__':main()
