"""CP1. Boolean outcome panels for conditional and experience-dependent motor rules.
The trial is a mechanically screened opportunity from CA and has no probabilistic bonus.
"""
from motor_audit import *
from io_apex import OUT,put,get,sha,dump
from time import perf_counter
from itertools import product
from device_log import Meter,model
CP=OUT/'object/allocation/axis_choice/experience'
ROM=(40,50,60,70,72)
FRICTION=(.8,1.,1.2)
POWER=(.8,.9,1.,1.1,1.2)
OFFSET=(-2,-1,0,1,2)
OFFER=tuple(range(40,100,10))
def prepare():
    j,axis,sh,kg=np.indices((165,11,3,20)).reshape(4,-1)
    cfg=np.tile(DEFAULTS,(len(j),1))
    g=np.tile(np.r_[G0,0.,0.],(len(j),1))
    g[:,3]=np.log([pb.build_parcel(k,0).L for k in pb.PERCENT])[j//15]
    g[:,26]=np.array(pb.DELTA)[j%15];g[:,27]=np.array(ANGLES)[axis]
    what=np.array([sh,kg]).T.copy()
    return g,cfg,what
def make():
    CP.mkdir(exist_ok=True,parents=True)
    assert ANGLES==list(range(-20,21,4)) and ASPECTS==[.55,.70,1.] and MASS_GRID==list(range(20,211,10))
    assert pb.DELTA==list(range(-70,71,10))
    g,cfg,what=prepare()
    print('panel',len(g))
    sh=(len(ROM),2,len(FRICTION),len(POWER),165,11,3,20)
    z=np.empty(sh,'?')
    samples=0;high=0.;press=100.;timing=[]
    selected=[];sel=[]
    t0=perf_counter()
    models=[Motor(True),Motor(False)]
    print('prepared',perf_counter()-t0,flush=True)
    rg=np.random.Generator(np.random.Philox(37014854))
    with Meter(.5) as meter:
        for i,j,k,l in product(*(range(n) for n in sh[:4])):
            g[:,5]=np.log(ROM[i]/40.)
            cfg[:,4]=FRICTION[k];cfg[:,5]=POWER[l];cfg[:,6]=j
            output=[]
            for index,a in enumerate(models):
                t=perf_counter()
                out=a.probe(g,cfg,what)
                output.append(out)
                timing.append(dict(rom=ROM[i],norm=j,mu=FRICTION[k],force=POWER[l],cpu=index,seconds=perf_counter()-t))
            a,b=output
            assert np.isfinite(a).all() and np.isfinite(b).all()
            np.testing.assert_array_equal(a[:,11:13],b[:,11:13])
            high=max(high,float(np.max(abs(a-b)/np.maximum(1.,abs(b)))))
            samples+=a.size
            assert np.array_equal(b[:,12],b[:,12]>0.)
            # A successful check cannot have an unresolved safety classification.
            assert np.array_equal(b[:,12]>0,(b[:,11]>0)&(b[:,13]<=1.))
            z[i,j,k,l]=b[:,12].reshape(*sh[4:])
            press=min(press,float(abs(1-b[b[:,11]>0,13]).min(initial=100.)))
            loc=rg.choice(len(g),16,replace=False)
            selected.append([v[loc] for v in (g,cfg,what)])
            sel.append(b[loc])
        print('body',high,press,flush=True)
    assert high<1.e-10 and press>1.e-8
    # External to the crossover kernels, rebuild tensors and force vectors.
    x=reference(*[np.concatenate(v) for v in zip(*selected)])
    b=np.concatenate(sel)
    np.testing.assert_array_equal(x[:,11:13],b[:,11:13])
    err=float(np.max(abs(x-b)/np.maximum(1.,abs(b))))
    assert err<1.e-9
    for i in [0,1,3]:
        assert np.all(np.diff(z.astype('i1'),axis=i)*(1 if i!=1 else -1)>=0)
    pilot=z[2,0,1,2,:,:,1,2:8]
    assert pilot.any(1).sum()==588 and pilot.sum(2).max(1).sum()==523
    file=CP/'availability.npz'
    np.savez_compressed(file,feasible=z)
    data=dict(rom=ROM,norm=['axis','resultant'],friction=FRICTION,power=POWER,percent=pb.PERCENT,
              mm=pb.DELTA,tilt=ANGLES,aspect=ASPECTS,kg=MASS_GRID,offset=OFFSET,offered=OFFER)
    dump(CP/'timings.csv',timing)
    if meter.records:dump(CP/'device.csv',meter.records)
    report=dict(panel=data,shape=list(z.shape),schedules=z.size,legal=int(z.sum()),dimensions=samples,
         max_ratio=high,effort_margin=press,independent=int(len(x)),check_error=err,
         cpu_seconds=sum(r['seconds'] for r in timing if r['cpu']),gpu_seconds=sum(r['seconds'] for r in timing if not r['cpu']),
         sha256=sha(file),input={k:sha(CA/k) for k in ['arcs.csv','reference.csv.gz','design.json']},
         profile=model(),meter=meter.stats(),seconds=perf_counter()-t0)
    put(CP/'table.json',report)
    print({k:v for k,v in report.items() if k not in ['profile','input','panel','meter']},flush=True)
if __name__=='__main__':make()
