"""Reintegrate locked clearance-constrained designs. No route substitutions or hidden trial repeats."""
from common import *
import factorial as fx,feedback as fb,feedback_cross as fc,path_audit as pa
from monitor import Meter
from argparse import ArgumentParser
from xml.etree import ElementTree as ET
from scipy.ndimage import label
import gzip
OUT=RES/'clearance/verification'
def panel():
    pool={}
    plans=readj(OUT.parent/'plans.json')
    for k,z in plans.items():
        primary=np.array(z['a'])
        for h,v in [('H0',fx.X0),('C2',fx.designs()['C2'][0])]:
            a=v.copy();a[19:22]=primary[19:22];a[27:]=primary[27:]
            q=fx.evaluate(a,detail=True)
            assert q['feasible']>=1.-1e-8 and abs(q['shape']['mass']-fx.M0)<1.e-8
            pool[k+'-'+h]=(a,dict(bitmap_file=k,bitmap_hash=z['sha'],tensor_fraction=.5))
    return pool
def XML_check(src):
    a=ET.fromstring(gzip.decompress((src/'configuration.xml.gz').read_bytes()))
    sect=[pa.board(a.find("JOINT[@ID='"+n+"']")) for n in pa.bones]
    def signature(q,d,c):
        pts=np.argwhere(q)[:,::-1]+.5
        X=(pts-c)*d
        dx,dy=d
        return np.r_[len(pts)*dx*dy,(X.T@X*dx*dy).flatten()]
    for k in range(3):
        mask,d,c=sect[k];left,v,w=sect[k+3]
        assert np.array_equal(mask,left[::-1]) and np.array_equal(d,v)
        A=signature(*sect[k]);B=signature(*sect[k+3])
        assert np.max(abs(A-B*np.array([1,1,-1,-1,1])))<1.e-12
        assert label(mask)[1]==[1,2,1][k] and label(~mask)[1]==[2,3,4][k]
    return True
def movements(trials,path,n,trace=True,logname='clearance_check',local_only=False):
    fx.lens0('4')
    todo=[];plus=[]
    for test in trials:
        for key,(a,kw) in path.items():
            for contact in ('box','disk'):
                for proj in fx.MODES:
                    tag=f'{key}_{test}_{contact}_{proj}'
                    opts={**kw,**trials[test],'solver':proj,'threshold':400.,'contact_model':contact}
                    write_trace=bool(trace and (not local_only or proj=='local'))
                    todo.append((a,tag,OUT/'ode',10.,50 if write_trace else 0,opts))
                    plus.append((key,test,contact,proj,4.,.04,.050,.024,.10,OUT/'G19',write_trace,OUT/'ode'/tag,fb.BASE_T))
    with Meter(logname,.5) as m:
        m.stage='open';raw=fx.group_jobs(todo,OUT/'open.csv',n)
        for job in todo:XML_check(OUT/'ode'/job[1])
        fb.set_reference()
        m.stage='closed';results=fb.execute(plus,OUT/'closed.csv',n)
    q=fx.cases()[1]
    assert not any(r.get('cone_nonconv',0) for r in raw)
    assert not any(r.get('nonconv',0) for r in results)
    fc.export(results)
    for r in results:r['pass']=r['structural']
    pairs=[]
    for control,records in [('S4',raw),('G19',results)]:
        v=fx.combine(records,q)
        for row in v:
            row['control']=control
            print(control,row['key'],row['case'],round(row['peak'],3),row['qualified'],flush=True)
            pairs.append(row)
    table(OUT/'pairs.csv',pairs)
    return pairs,int(sum(r['steps'] for r in raw+results))
def spatial(pairs):
    records=[];hits=[]
    for r in pairs:
        for mode in ['box','disk']:
            name=r['key']+'_'+r['case']+'_'+mode+'_local'
            src=OUT/'ode'/name
            z=src if r['control']=='S4' else OUT/'G19'/name
            key=f"{r['key']}_{r['case']}_{mode}_{r['control']}"
            meta,v,_,data=pa.audit(key,(src,z),48,False,True)
            a=data[data[:,10]>0]
            old=a[a[:,8]<=0]
            inc=old[:,8]-old[:,7]
            meta['old_deeper_5mm_frames']=len(np.unique(old[inc>.005,0]))
            meta['maximum_extra_depth_mm']=inc.max()*1e3
            meta['lost_positive_clearance_frames']=len(np.unique(a[(a[:,8]>0)&(a[:,7]<0),0]))
            meta['worst_depth_old_mm']=-old[:,7].min()*1e3
            meta['T']=len(np.load(z/'trace.npz')['time'])
            records.append(meta)
            for col in ['T','frames_with_new','new_consistent_limb_frames','old_deeper_5mm_frames','maximum_extra_depth_mm','lost_positive_clearance_frames']:
                r[mode+'_'+col]=meta[col]
            hits+=v
        r['no_new']=r['complete'] and not (r['box_frames_with_new'] or r['disk_frames_with_new'])
        r['no_worsening']=r['no_new'] and not (r['box_old_deeper_5mm_frames'] or r['disk_old_deeper_5mm_frames'])
        table(OUT/'routes.csv',records);table(OUT/'shafts.csv',hits)
    table(OUT/'validation.csv',pairs)
    return records
def main():
    p=ArgumentParser()
    p.add_argument('--threads',type=int,default=8)
    args=p.parse_args()
    t=time.perf_counter()
    OUT.mkdir(exist_ok=True)
    trials={'P00':{'traction':.85},'Q00':{'traction':1.}}
    designs=panel()
    plan=dict(cases=trials,designs=designs,control=['S4','G19'],contact=['box','disk'],axes=fx.MODES,prior=sha(OUT.parent/'plans.json'))
    writej(OUT/'protocol.json',plan)
    checkpoint('clearance_verification_start',protocol=sha(OUT/'protocol.json'))
    pairs,steps=movements(trials,designs,args.threads)
    records=spatial(pairs)
    s=dict(n=len(pairs)*4,steps=steps,quadruples=len(pairs),valid=sum(r['qualified'] for r in pairs),no_new=sum(r['no_new'] for r in pairs),
        qualified_no_new=sum(r['qualified'] and r['no_new'] for r in pairs),qualified_stable=sum(r['qualified'] and r['no_worsening'] for r in pairs),
        frames=sum(v['T'] for v in records),npaths=sum(v['n_paths'] for v in records),seconds=time.perf_counter()-t)
    print(s)
    writej(OUT/'summary.json',s);checkpoint('clearance_test',**s)
if __name__=='__main__':main()
