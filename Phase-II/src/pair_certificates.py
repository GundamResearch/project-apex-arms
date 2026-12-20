"""CN1. Rerunnable interval tree + independent higher-precision pass."""
from reach_pair import *
from time import perf_counter
NEGATIVE=dict(
   signed=({},dict(plane=True)),cone=({},{}),
   torque=(dict(elbow='189.761'),{}),
   friction=(dict(mu='1.01808'),{}),
   travel=(dict(angle='60.392'),{}),
   field=({},dict(span='20.751')),
   reallocate=(dict(shift=-1),{}),
   biased=(dict(squeeze='1.025',elbow='190.830'),{}),
   split=(dict(squeeze='1.025',shift=-3),{}),
   signed20=(dict(shift=-19),dict(plane=True)))
EXPECTED=[(dict(elbow='189.762'),{}),(dict(mu='1.01810'),{}),
          (dict(angle='60.393'),{}),({},dict(span='20.753')),
          (dict(shift=-2),{}),(dict(squeeze='1.025',shift=-4),{})]
def reset(p):
    import steer_arm
    wh.ctx.prec=p
    for f in (wh.coordinate,steer_arm.basis_ball):f.cache_clear()
def run():
    D0.mkdir(exist_ok=True,parents=True)
    start=perf_counter();rows=[]
    for prec in (112,192):
        reset(prec)
        for key,(init,solver) in NEGATIVE.items():
            p=Pair(**init)
            r,b=prove(p,**solver)
            assert not r['unresolved'] and not r['pending']
            d=D0/(key+'_'+str(prec))
            d.with_suffix('.bin').write_bytes(zlib.compress(b,9))
            r.update(bin_sha256=sha(d.with_suffix('.bin')))
            put(d.with_suffix('.json'),r)
            rows.append(dict(name=key,precision=prec,nodes=r['nodes'],leaves=sum(r['leaves'].values()),
                depth=r['depth'],seconds=r['seconds'],sha256=r['bin_sha256'],**r['leaves']))
            print(prec,key,r['nodes'],round(r['seconds'],3),flush=True)
    reset(112)
    for r in rows:
        for name in ['support','inward','heavy','joint','range']:r.setdefault(name,0)
    dump(D0/'negative.csv',rows)
    positive=[]
    for j,(a,b) in enumerate(EXPECTED):
        r,t=prove(Pair(**a),**b)
        assert r['unresolved']
        positive.append(r)
    put(D0/'ambiguous.json',dict(seconds=perf_counter()-start,examples=positive))
def replay():
    for a in readcsv(D0/'negative.csv'):
        p=int(a['precision']);name=a['name']
        f=D0/(name+'_'+str(p)+'.bin')
        assert sha(f)==a['sha256']
        reset(p)
        k,u=NEGATIVE[name]
        r,b=prove(Pair(**k),check=zlib.decompress(f.read_bytes()),**u)
        assert not r['unresolved'] and not r['pending']
    reset(112)
    print('Verified all bisections and interval inequalities')
if __name__=='__main__':
    import sys
    replay() if '--replay' in sys.argv else run()