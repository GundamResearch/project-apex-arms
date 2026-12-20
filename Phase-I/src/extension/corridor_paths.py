"""Matched exterior comparison on every available frame of each L16 history.
Use the reference silhouette in the candidate frame so that motion is held fixed.
"""
from plan12 import *
import path_audit as pa
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
Y=RES/'corridor16c'
def one(args):
    case,law,res=args;name=f'N_{case}_L_{law}_local'
    src=Y/'inputs'/f'N_{case}_L';path=Y/'runs'/name
    dst=Y/'clearance'/(name+f'_{res}.json')
    key=sha(path/'trace.npz');param=sha(src/'configuration.xml.gz')
    if dst.exists():
        result=readj(dst)
        assert result[0]['sha_trace']==key and result[0]['sha_input']==param
        return result
    v,by,_,data=pa.audit(name,(src,path),res,False,True)
    z=readj(path/'meta.json');assert v['sha']==key
    free=data[data[:,10]>0];out=[]
    for i in [-1,0,1,2]:
        p=free if i<0 else free[free[:,2].astype(int)%3==i]
        region=['Thigh','Shank','Tarsus'][i]if i>=0 else'All'
        indices=lambda sel:len(np.unique(p[sel,0]))
        old=p[:,8];new=p[:,7];loss=(old>0)&(new<0)
        wall=(old<=0)&(old-new>.005)
        intr=p[:,11]>0
        res0=loss|wall|intr
        if i==-1:assert indices(intr)==v['frames_with_new']
        worst=old-new
        out.append(dict(case=case,law=law,arc=res,region=region,frames=v['T'],duration=z['time_s'],finished=int(z['complete']),
           valid=int(z['comparable']),crossings=len(p),old_deep=indices(old<-.005),deep=indices(new<-.005),
           intrusive=indices(intr),lost=indices(loss),worse=indices(wall),affected=indices(res0),
           early=indices(res0 & (p[:,0]<400)),max_deeper_mm=1000*worst[old<=0].max(initial=0.),
           sha_trace=key,sha_input=param))
    writej(dst,out)
    return out
def run(workers=4,partial=False):
    cases=readj(Y/'protocol.json')['cases']
    opts=[(c['case'],g,r)for c in cases for g in LAWS for r in [48,96]if r==48 or c['case']in ('P01','Q01','P02','P03','P04')]
    if partial:opts=[(a,b,c)for a,b,c in opts if (Y/'runs'/f'N_{a}_L_{b}_local'/'meta.json').is_file()]
    (Y/'clearance').mkdir(exist_ok=True)
    stats=[]
    with Meter('corridor_paths',1.)as m,ThreadPoolExecutor(workers)as pool:
        m.stage='clearance'
        for n,group in enumerate(pool.map(one,opts),1):
            stats+=group
            if n%12==0:print('Audited',n,'of',len(opts),flush=True)
    if partial:return
    assert len(stats)==4*138
    table(Y/'held_paths.csv',stats)
    shutil.copyfile(Y/'held_paths.csv',ROOT/'publication/data/L16_paths.csv')
    for grp in ('All','Thigh','Shank','Tarsus'):
        q=[r for r in stats if r['region']==grp and r['arc']==48]
        print(grp,'histories with worsening',sum(r['affected']>0 for r in q),'of',len(q),
              'in first two seconds',sum(r['early']>0 for r in q),'max loss',max(r['max_deeper_mm']for r in q))
    checkpoint('L16_paths',sha=sha(Y/'held_paths.csv'),records=len(stats))
if __name__=='__main__':run(int(sys.argv[1]),'--partial'in sys.argv)