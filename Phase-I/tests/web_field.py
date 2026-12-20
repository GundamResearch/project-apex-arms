"""Verify all spatial fields via the offline GUI, then decode one complete CSV at an arbitrary frame.
Recompute stress independently, directly on the original refined Q4 trial without the field coefficient export.
"""
from web_review import *
import margin_capture as mc,section_fem as fem
from scipy.signal import sosfilt,butter
def test():
    t=time.perf_counter()
    F=RES/'margin'
    described={r['tag']:r for r in readtab(F/'fields.csv')}
    exact={(r['key'],r['control'],r['ground'],r['shaft']):r for r in readtab(F/'fine.csv') if r['level']=='3'}
    assert len(exact)==len(described)==72
    seen=set()
    with browser(1510,1006) as p:
        p.set_default_timeout(45000)
        errors,web=load(p)
        p.click('[data-tab="evidence"]');p.click('#studyNav [data-key="field"]')
        p.wait_for_selector('#fdFacts[data-stat]')
        shot(p,'field',True)
        state=lambda:json.loads(p.locator('#fdFacts').get_attribute('data-stat'))
        select=lambda name,key:p.select_option('#fd'+name,str(key))
        assert state()['id']=='RC3B-H0_S4_box_4'
        dev=0.;n_total=0
        for k,c in mc.TARGETS:
            select('Key',k+'_'+c)
            for g in mc.CONTACT:
                select('Law',g)
                for i,m in enumerate(mc.pa.bones):
                    select('Bone',i);s=state()
                    r=exact[k,c,g,m];row=described[s['id']]
                    assert m==row['shaft'] and s['slot']==2001 and s['step']==round(1.e4*float(r['area95_s']))
                    assert s['points']==int(r['elements'])*4
                    err=abs(s['p95']-float(r['area95']))
                    assert err<=float(row['roundoff_MPa'])+1.e-8
                    assert abs(s['m']-float(row['vm_max']))<.0001
                    dev=max(err,dev);seen.add(s['id']);n_total+=s['points']
        assert len(seen)==72
        select('Key','RC3B-H0_S4');select('Law','box');select('Bone',4)
        p.locator('#fdMap').hover()
        p.click('#fdToGait')
        p.wait_for_function("()=>S.tab==='gait' && $('busy').hidden && S.id==='RC3B' && S.test==='S4_box' && S.mode==='l' && S.selected===4")
        assert abs(p.evaluate('S.time')-8.4494)<.006
        p.click('[data-tab="evidence"]')
        p.locator('#fdTrace').click(position={'x':158,'y':121})
        assert state()['slot']<2001
        p.eval_on_selector('#fdFrame',"(el)=>{el.value='1705';el.dispatchEvent(new Event('input'))}")
        assert state()['slot']==1705
        board,L=next((q,l) for bone,q,l in mc.streams('RC3B-H0','S4','box') if bone=='LeftMidShankJoint')
        mask,pitch,_=board
        _,xy,phi=fem.warping(mask,pitch,3)
        q=sosfilt(butter(2,5.,fs=10000,output='sos'),L[:,1],axis=0)[1705*50]
        sig=phi[:,:3]@q[:3]*1.e-6;tau=abs(q[3]*phi[:,3])*1.e-6;vm=fem.vm_points(q,phi)*1.e-6
        for v,x in [('tau',tau),('sigma',abs(sig)),('vm',vm)]:
            p.click('#fdView [data-key='+v+']')
            s=state()
            assert abs(x.max()-s['m'])<1.e-4 and abs(np.percentile(x,95)-s['p95'])<1.e-4
        v=records('#evidenceCsv',p)
        assert len(v)==len(vm) and int(v[0]['step'])==85251
        vals=np.array([[a[k] for k in ['point','x_mm','y_mm','sigma_MPa','abs_tau_MPa','vm_MPa']] for a in v],float)
        err=abs(vals-np.c_[np.arange(len(vm)),xy*1000,sig,tau,vm]).max(0)
        assert max(err[:4])<1.e-8 and max(err)<1.e-4
        p.click('#fdPeak');assert state()['step']==84494
        for w in [320,387,640,699,818,993,1074,1264]:
            p.set_viewport_size(dict(width=w,height=926));p.wait_for_timeout(90)
            assert p.evaluate("document.documentElement.scrollWidth")<=w+1,w
            if w==387:shot(p,'fieldSmall',True)
        assert not errors and not web
        out=dict(cases=len(seen),compared_gauss=n_total,max_p95_err=dev,csv_points=len(vm),max_error=err.tolist(),
           elapsed=time.perf_counter()-t,errors=errors,outbound=web)
        print(out);writej(LOG/'offline_field_test.json',out)
if __name__=='__main__':test()
