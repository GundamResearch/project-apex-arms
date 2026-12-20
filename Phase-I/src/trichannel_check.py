"""Graph reconstruction into exact mass ledgers and paired body/solver verification."""
from common import *
import clearance_tests as test,medulla_check as mc
import factorial as fx, path_audit as pa
from trichannel_loads import TC
from argparse import ArgumentParser
from xml.etree import ElementTree as ET
import gzip
def choices():
    patterns=readj(TC/'patterns.json')
    assert sha(TC/'patterns.json')==readj(TC/'search.json')['signature']
    original=mc.subjects(.5)[0]
    models={};store=[]
    for stem in ['MD3','MD5']:
        src=readj(IN/'patterns'/(stem+'.json'))
        for name,p in patterns.items():
            leg=stem+name
            params={**src['patterns'],'Tarsus':p}
            file=IN/'patterns'/(leg+'.json')
            writej(file,dict(name=leg,patterns=params))
            for h in ['H0','C2']:
                u,v=original[stem+'-'+h]
                a=u.copy();a[29]=1.
                q=fx.evaluate(a,detail=True)
                assert min(q['checks'][:5]+q['checks'][6:])>=1.-1.e-9
                assert abs(a[21]-1)<1.e-12
                key=leg+'-'+h
                models[key]=(a,dict(bitmap_file=leg,bitmap_hash=sha(file),tensor_fraction=.5))
                store.append(dict(key=key,base=stem,head=h,profile=name,kg=q['mass'],body_pass_except_original_stress=True,
                    mineral_delta=fx.K[5:8]@(a[19:22]-1.),sha=sha(file)))
    table(TC/'assignments.csv',store)
    return models
def verify(pool,folder):
    mr=[];z=np.load(TC/'training.npz')
    for key in pool:
        path=folder/'ode'/(key+'_P00_box_local')
        q=ET.fromstring(gzip.decompress((path/'configuration.xml.gz').read_bytes()))
        joint=q.find("JOINT[@ID='RightMidTarsusJoint']")
        m,d,c=pa.board(joint)
        i,j=np.where(m);X=(np.c_[j,i]+.5-c)*d
        G=np.c_[np.ones(len(i)),X[:,1],-X[:,0]]
        area=d.prod()*len(i)
        assert abs(area-.01755)<1.e-10
        B=np.linalg.solve(G.T@G*d.prod(),G.T)
        L=z['loads']
        from scipy.spatial import ConvexHull
        maximum=abs(L@B[:,ConvexHull(X).vertices]).max()*1e-6
        goal=float(next(r['full_MPa'] for r in readtab(TC/'winners.csv') if r['code']==key.split('-')[0][3:]))
        assert abs(maximum-goal)<1.e-7
        mr.append(dict(key=key,area_m2=area,check_MPa=maximum,error=maximum-goal))
    table(TC/'geometry_audit.csv',mr)
def main():
    p=ArgumentParser();p.add_argument('--plan',action='store_true');p.add_argument('--threads',type=int,default=16)
    args=p.parse_args()
    trials={'P00':{'traction':.85},'Q00':{'traction':1.}}
    test.OUT=TC/'verification';test.OUT.mkdir(exist_ok=True)
    pool=choices()
    card=dict(choices=pool,sets=len(pool)*4,solves=len(pool)*16,provenance=sha(TC/'patterns.json'),trials=trials,controls=['S4','G19'])
    writej(test.OUT/'protocol.json',card)
    checkpoint('trichannel_validate',sha=sha(test.OUT/'protocol.json'),n=card['solves'])
    if args.plan:return
    start=time.perf_counter()
    pairs,steps=test.movements(trials,pool,args.threads,True,'tc_validation',True)
    verify(pool,test.OUT)
    records=test.spatial(pairs)
    assert len(pairs)==len(pool)*4
    summary=dict(n=len(pairs)*4,groups=len(pairs),steps=int(steps),qualified=sum(r['qualified'] for r in pairs),
          no_new=sum(r['qualified'] and r['no_new'] for r in pairs),stable=sum(r['qualified'] and r['no_worsening'] for r in pairs),
          paths=sum(d['n_paths'] for d in records),time_s=time.perf_counter()-start)
    writej(test.OUT/'summary.json',summary);checkpoint('trichannel_result',**summary);print(summary)
if __name__=='__main__':main()