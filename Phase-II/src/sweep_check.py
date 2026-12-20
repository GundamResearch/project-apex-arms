"""Verify unchanged branches, charge, event position, independent CPU arithmetic and replays."""
from sweep_gate import *
def pilot():
    z=Dynamic('broad')
    y=Dynamic('broad',device=False)
    u=FreeUse(case='broad')
    report=[]
    for idx in (0,1269,1825):
        for mode in (0,2,5,6,8,9):
            h=first_setting(idx,386+idx,mode,True)
            files=[]
            for s in (z,y):
                initialize(s,h,3)
                s.store_events(50000)
                t=perf_counter()
                d=s.run([0,1,2,3,4],5,keep=True)
                v,e=s.export()
                assert v[...,6].sum()==d['snapshot'][...,[FIELDS['focal.held'],FIELDS['rival.held']]].sum()
                files.append((d,v,e))
            (d,v,e),(a,b,g)=files
            for key in ('genes','snapshot','qc','terminal'):
                np.testing.assert_allclose(d[key],a[key],rtol=1.e-10,atol=1.e-8)
            np.testing.assert_array_equal(d['qc'][...,:4],a['qc'][...,:4])
            np.testing.assert_array_equal(b,v)
            np.testing.assert_allclose(e,g,rtol=1.e-11,atol=1.e-9)
            if len(e):
                r=chord.trial(e[:,:10],(mode-1)%3+1,0.,DENSE,device=False)
                assert (r[:,0]==5.).all()
            if mode in (0,2,8,9):
                h['filter']=mode if mode<4 else 0
                if mode in (8,9):h['use']='off'
                initialize(u,h,3)
                base=u.run([0,1,2,3,4],5,keep=True)
                for key in ('genes','snapshot','qc','terminal'):np.testing.assert_array_equal(base[key],d[key])
            report.append(dict(id=idx,mode=mode,held=len(e),events=int(v[...,:6].sum()),
                err=float(abs(d['snapshot']-a['snapshot']).max()),entropy=float(abs(d['genes']-a['genes']).max())))
            print(idx,mode,int(v[...,:6].sum()),len(e),flush=True)
    BP7.mkdir(exist_ok=True,parents=True)
    dump(BP7/'checks.csv',report)
    for i in [0,1269,1825]:
        for mode in (0,2,5,6):
            t=perf_counter()
            h=first_setting(i,415+i,mode)
            initialize(z,h,64);z.store_events(120000,16)
            r=z.run([0,15,31,63],finish=64)
            print('time',i,mode,np.round(perf_counter()-t,4),z.export()[0].sum((0,1,2,3)).tolist(),flush=True)
if __name__=='__main__':pilot()
