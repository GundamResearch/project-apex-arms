"""BP9. Identity when the force test is observational and replay controls."""
from pressure_gate import *
def check():
    path=PRESS/'qa';path.mkdir(exist_ok=True,parents=True)
    v=[];w=[]
    show=['sweep','anatomy','needs','able','expense','needs']
    for device in (True,False):
        m=Physical(device=device)
        for j,key in enumerate(show):
            tag='axial' if j in (0,1,5) else 'rise'
            s=first_setting(1825,4051,6)|dict(case='broad',rival='off')
            m.set_policy(key,tag)
            if j==0:
                r=Replay('broad',device,warp=1 if device else 0)
                base,a=collect(r,s,2,1)
            if device and j==1:
                # retain one compact observational tape for diagnosing the force filters
                checkpointer(path/'test.npz',dict(begin=a['start'],model='swept',id=1825),dict(events=base['events']))
            out,q=archive_load(m,s,2,1)
            if j==0:
                for k in ('duration','terminal','adult','trend','bounds','fate','effort','transmission','derived','first','certified','stage_counts','events'):
                    np.testing.assert_array_equal(base[k],out[k],err_msg=k)
            if device:w.append(out)
            err=0.
            if not device:
                for k in ('duration','terminal','adult','trend','bounds','fate','effort','transmission','derived','first','certified','stage_counts','events','strength'):
                    x=out[k];y=w[j][k]
                    np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-9,err_msg=k)
                    if x.size:err=max(err,float(np.nanmax(abs(x.astype('f8')-y))))
                for k in ('duration','terminal','fate','first','certified','stage_counts','strength'):
                    np.testing.assert_array_equal(out[k],w[j][k])
            u=dict(device=device,key=key,side=tag,extra_calls=q['call_count'],eligible=q['qualified'],
                        stat=out['strength'].sum((0,1)).tolist(),error=err,seconds=q['gpu_s'])
            print(u,flush=True);v.append(u)
    put(path/'checks.json',dict(results=v,layout=APPEND))
if __name__=='__main__':check()
