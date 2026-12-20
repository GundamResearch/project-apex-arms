"""Locked 10-second replay and all-six-plane check with three radial inertia policies."""
import clearance_tests as test
from common import *
import factorial as fx
from argparse import ArgumentParser
from medulla import MD
from xml.etree import ElementTree as ET
import path_audit as pa, gzip
def subjects(frac):
    plans=readj(MD/'plans.json');assert len(plans)==2
    pool={};checks=[]
    for name,r in plans.items():
        base=np.array(r['a'])
        for h,x in [('H0',fx.X0),('C2',fx.designs()['C2'][0])]:
            a=x.copy();a[19:22]=base[19:22];a[27:30]=base[27:30]
            q=fx.evaluate(a,detail=True)
            assert abs(q['shape']['mass']-fx.M0)<1.e-8
            assert min(q['checks'][:5]+q['checks'][6:])>=1.-1.e-9
            key=name+'-'+h
            pool[key]=(a,dict(bitmap_file=name,bitmap_hash=r['sha'],tensor_fraction=frac))
            checks.append(dict(key=key,kg=q['shape']['mass'],criterion6_unaltered=q['checks'][5],proxy_unaltered=q['feasible'],
                nominal_m5_proxy=q['bite'],reach=q['reach'],yaw_before_radial=q['yaw']))
    return pool,checks
def independent_section(name,folder):
    d=readj(MD/'plans.json')[name]
    xml=ET.fromstring(gzip.decompress((folder/'configuration.xml.gz').read_bytes()))
    from robust import AREAS
    cloud=np.load(RES/'robust/clouds.npz')
    rows=[]
    for k in range(3):
        mask,pitch,ctr=pa.board(xml.find("JOINT[@ID='"+pa.bones[k]+"']"))
        y,x=np.where(mask);ps=(np.c_[x,y]+.5-ctr)*pitch
        moment=np.linalg.inv(np.c_[ps[:,1],-ps[:,0]].T@np.c_[ps[:,1],-ps[:,0]]*pitch.prod())
        area=len(y)*pitch.prod()
        L=cloud['nominal'+str(k)]
        b=moment@np.stack([ps[:,1],-ps[:,0]])
        peak=max((L[j:j+256,:1]/area+L[j:j+256,1:]@b).max() for j in range(0,len(L),256))*1e-6
        e=peak-d['sections'][k]['stress']
        assert abs(area-AREAS[k]*d['budget'][k])<1.e-11 and abs(e)<1.e-7,(e,area)
        rows.append(dict(name=name,k=k,area=area,peak=peak,difference=e,dx=pitch[0],dy=pitch[1]))
    return rows
def run():
    p=ArgumentParser();p.add_argument('--threads',type=int,default=4);args=p.parse_args()
    t=time.perf_counter()
    choices={'P00':dict(traction=.85),'Q00':dict(traction=1.)}
    fracs={'mid':.5,'zero':0.,'all':1.}
    plan=dict(arms=fracs,cases=choices,subjects=list(subjects(.5)[0]),controllers=['S4','G19'],sha=sha(MD/'plans.json'),n=192)
    writej(MD/'validation_protocol.json',plan)
    checkpoint('medulla_validate',sha=sha(MD/'validation_protocol.json'))
    series=[];runsteps=0;paths=0
    for name,part in fracs.items():
        test.OUT=MD/name
        test.OUT.mkdir(exist_ok=True)
        pool,c=subjects(part)
        table(test.OUT/'proxy.csv',c)
        pairs,steps=test.movements(choices,pool,args.threads,True,'validate_'+name,True)
        rows=[]
        for key in ('MD3','MD5'):
            rows+=independent_section(key,test.OUT/'ode'/(key+'-H0_P00_box_local'))
        table(test.OUT/'section_check.csv',rows)
        records=test.spatial(pairs)
        for r in pairs:
            r.update(inertia=part,arm_label=name)
            r['qualified_clear']=r['no_worsening'] and r['qualified']
        series+=pairs;runsteps+=steps;paths+=sum(r['n_paths'] for r in records)
        table(MD/'validation.csv',series)
        v=dict(arm=name,n=4*len(pairs),qualified=sum(r['qualified'] for r in pairs),
               qualified_clear=sum(r['qualified_clear'] for r in pairs),n_no_new=sum(r['no_new'] for r in pairs),
               n_stable=sum(r['no_worsening'] for r in pairs),steps=steps,seconds_so_far=time.perf_counter()-t)
        print(v,flush=True);checkpoint('medulla_verification_arm',**v)
    summary=dict(n=4*len(series),groups=len(series),qual=sum(r['qualified'] for r in series),
      joint=sum(r['qualified_clear'] for r in series),steps=runsteps,n_paths=paths,seconds=time.perf_counter()-t)
    writej(MD/'verification.json',summary);checkpoint('medulla_verified',**summary);print(summary)
if __name__=='__main__':run()
