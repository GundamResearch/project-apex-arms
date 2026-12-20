"""Read the actual offline time series. Compare peak decisions, drift time, energy windows and all export controls."""
from web_review import *
from common import readj
import itertools
def check(partial):
    begin=time.perf_counter()
    MR=RES/'multirate';CP=RES/'compliance';PW=RES/'power'
    base=readtab(MR/'groups.csv')
    groups=base if partial else base+readtab(CP/'paired.csv')
    work={(r['key'],r['control'],r['contact'],r['window']):r for r in readtab(PW/'windows.csv')}
    n=ng=nd=rows=0;dev=0.
    with browser(1490,977) as p:
        errors,web=load(p);p.set_default_timeout(30000)
        p.click('[data-tab="evidence"]');p.click('#studyNav [data-key="timing"]')
        p.wait_for_selector('#tmFacts[data-stat]')
        select=lambda part,val:p.select_option('#tm'+part,val)
        view=lambda k:p.click(f'#tmMode [data-key="{k}"]')
        state=lambda:json.loads(p.locator('#tmFacts').get_attribute('data-stat'))
        assert state()['k']=='RC3B-H0' and state()['mode']=='peak'
        shot(p,'timing',True)
        p.locator('#tmPlot').click(position={'x':165,'y':94})
        assert p.locator('#tmSlide').input_value()!='1000'
        a=records('#evidenceCsv',p);rows+=len(a)
        for u in sorted({r['step_us'] for r in a}):
            q=[r for r in a if r['step_us']==u]
            name=(CP/'constant' if float(u)<25 else MR)/'runs'/f'RC3B-H0_S4_disk_local_{u}'
            with np.load(name/'sample.npz') as z:
                assert np.allclose(z['time'],[float(v['time_s']) for v in q],atol=1.e-10,rtol=0)
                assert np.allclose(np.abs(z['stress']).max(1),[float(v['value_MPa']) for v in q],atol=1.e-8,rtol=0)
        keys=readj(MR/'protocol.json')['specimens']
        for k,c in itertools.product(keys,['S4','G19']):
            select('Model',k);select('Control',c)
            for rule in ('fixed','elastic'):
                if p.locator('#tmRule').is_disabled():
                    if rule=='elastic':continue
                else:select('Rule',rule)
                a=[r for r in groups if r['key']==k and r['control']==c and r.get('condition','fixed')==rule]
                if any('condition' in r for r in a):a=[r for r in a if 'condition' in r]
                assert a
                b=state()
                assert b['rule']==rule and b['passes']==sum(r['qualified']=='True' for r in a) and b['total']==len(a)
                assert abs(b['peak']-float(min(a,key=lambda r:float(r['us']))['max_MPa']))<1e-8
                ng+=len(a)
                if not partial and any('condition' in r for r in a):
                    view('drift')
                    for g in ['box','disk']:
                        select('Law',g)
                        all0=[r for r in readtab(CP/'halving.csv') if (r['key'],r['control'],r['condition'],r['contact'])==(k,c,rule,g)]
                        a0=min(all0,key=lambda r:float(r['fine_us']))['first_10cm_s']
                        assert state()['first']==(float(a0) if a0 else None)
                        nd+=1
                    view('peak')
        select('Model','RC3B-H0');select('Control','S4');select('Law','disk')
        view('drift');shot(p,'tmDrift',True)
        view('energy');shot(p,'tmEnergy',True)
        a=records('#tmSave',p);assert len(a)==78
        rows+=len(a);label='RC3B-H0_S4_disk'
        ref={r['muscle']:r for r in readtab(PW/'runs'/label/'actuators.csv')}
        for r in a:
            for j in ('net_J','pos_J','neg_J','metabolic_J','activation_s'):
                assert abs(float(ref[r['muscle']][j])-float(r[j]))<=1e-8
        v=records('#tmCurve',p);rows+=len(v)
        with np.load(PW/'runs'/label/'history.npz') as z:
            source=z['history'][:,0:5].copy();source[:,1:]*=.001
            b=np.array([[r[j] for j in ['t_s','net_kJ','positive_kJ','negative_kJ','metabolic_kJ']] for r in v],float)
            assert np.abs(b-source).max()<1.e-8
        v=records('#evidenceCsv',p);assert len(v)==8
        for k,c,g,h in itertools.product(keys,['S4','G19'],['box','disk'],['full','early','interior']):
            if state()['k']!=k:select('Model',k)
            if state()['c']!=c:select('Control',c)
            if state()['law']!=g:select('Law',g)
            select('Window',h);w=state()
            assert w['win']==h and w['mode']=='energy'
            for a in ('net','positive','metabolic'):
                u=work.get((k,c,g,h));v=work.get(('Stan-H0',c,g,h))
                if not u or not v:assert w[a] is None
                else:dev=max(dev,abs((float(u[a])/float(v[a])-1.)*100-w[a]))
            n+=1
        assert dev<1.e-10
        for mode in ['energy','drift','peak']:
            view(mode)
            for width in [320,390,679,932,1002,1230]:
                p.set_viewport_size(dict(width=width,height=905));p.wait_for_timeout(90)
                assert p.evaluate('document.documentElement.scrollWidth')<=width+1,(mode,width)
                if width==390:shot(p,'tmSmall'+mode,True)
        assert not errors and not web
        log=dict(errors=errors,outbound=web,comparisons=n,timing_groups=ng,drift_series=nd,downloaded_rows=rows+8,max_delta_error=dev,elapsed=time.perf_counter()-begin,partial=partial)
        writej(LOG/'offline_timing_test.json',log);print(log)
if __name__=='__main__':check('--partial' in sys.argv)
