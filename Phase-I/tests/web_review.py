"""Exercise the paired panels from the actual file URL. Decode downloaded files, compare every draw."""
from web_lab import *
from common import RES,readtab
import numpy as np
def records(btn,p):
    # Space consecutive test downloads. Fast repeated clicks can suppress a browser download.
    p.wait_for_timeout(180)
    with p.expect_download(timeout=25000) as dl:p.click(btn)
    f=dl.value
    with f.path().open(encoding='utf-8-sig',newline='') as csvfile:r=list(csv.DictReader(csvfile))
    f.delete()
    assert all(None not in t and None not in t.values() for t in r)
    return r
def run(early=False):
    t=time.perf_counter()
    check={}
    with browser() as p:
        errors,web=load(p)
        scope=p.locator
        js=p.evaluate
        def pick(k):
            p.click('#studyNav [data-key="'+k+'"]')
            p.wait_for_function("()=>!$('evidenceCsv').disabled")
            assert scope('#fault').is_hidden()
        def save(k):
            shot(p,k)
            p.set_viewport_size(dict(width=389,height=882))
            shot(p,k+'mobile',True)
            for w in [348,680,862,1058,1240,1478]:
                p.set_viewport_size(dict(width=w,height=930));p.wait_for_timeout(80)
                assert js('document.documentElement.scrollWidth')<=w+1,(k,w,js('document.documentElement.scrollWidth'))
        p.click('[data-tab="evidence"]');pick('mass');p.wait_for_selector('#mmView')
        z=np.load(RES/'mass_match/vectors.npz')
        for choice,field in [('strict','strict_vs_Stan'),('retained','stable_vs_Stan'),('i_early','same_size_early'),('n_early','normalized_early'),('all',None)]:
            p.select_option('#mmSet',choice)
            idx=np.flatnonzero(z[field]) if field else np.arange(len(z['index']))
            assert int(scope('#mmAt').get_attribute('max'))==len(idx)
            if not field:
                rows=records('#evidenceCsv',p)
                assert [r['id'] for r in rows]==z['names'].tolist()
                for flag,label in [('i','same_size'),('n','normalized')]:
                    for col in ['eligible','early','retained']:
                        assert np.array_equal([int(r[flag+'_'+col]) for r in rows],z[label+'_'+col])
                    vals=np.array([[float(r[prefix+'_'+k] or 'nan') for k in ['M5','start','brake','turn','lateral','margin','work','reach','foot']] for r in rows for prefix in [('scale_reference' if flag=='i' else 'scale_candidate')]])
                    ref=z[label+'_R'].T
                    assert np.nanmax(abs(vals-ref))<1.e-12
            check[choice]=len(idx)
        p.select_option('#mmSet','strict');p.click('#mmNext');p.click('#mmPrev')
        save('mass')
        name=scope('#mmName').inner_text().split()[0]
        p.click('#mmView');p.wait_for_function("()=>S.tab=='pool' && $('npoints').textContent.includes('个')")
        p.wait_for_timeout(380)
        assert name in scope('#pool').inner_text(),(name,scope('#pool').inner_text()[:240])
        p.click('[data-tab="evidence"]')
        pick('jaw')
        for k,folder,file,candidate,start in [('r','jaw_joint','paired','X1',370279),('q','pressure','raw','T1',370311)]:
            p.click('#jRounds [data-key="%s"]'%k)
            p.select_option('#rvProfile',candidate)
            data=np.load(RES/folder/(file+'.npz'))
            if k=='r':valid=data['reference_ok'];ratio=data[candidate][valid]/data['Stan'][valid]
            else:valid=data['valid'];ratio=data[candidate]/data['ref']
            table=readtab(RES/folder/'holdout.csv');profile=next(s for s in table if s['key']==candidate)
            expected=ratio.min(1)
            joint=expected/max(1,float(profile['crown'])**2)
            check[candidate]=[len(ratio),float((expected>1.05).mean()),float((joint>1.05).mean())]
            for opt,r in [('force',expected),('joint',joint)]:
                p.select_option('#rvMetric',opt)
                for cut in [7,2.1,15,0,5]:
                    p.eval_on_selector('#rvGate',"(q,v)=>{q.value=v;q.dispatchEvent(new Event('input'))}",cut)
                    got=scope('#jSummary strong').first.inner_text()
                    assert got==f"{100*(r>1+cut/100).mean():.2f}%",(opt,k,cut,got)
            if k=='r':p.select_option('#rvMetric','force')
            save('jawstudy_'+k)
            rows=records('#evidenceCsv',p)
            wt=np.array([int(r['index0'])+4096*(int(r['seed'])-start) for r in rows]);assert np.array_equal(wt,np.flatnonzero(valid))
            for col,values in [('R',expected),('Q',joint),('Q_capped',np.minimum(1.1,joint)),('force_ok',expected>1.05),('joint_ok',joint>1.05)]:
                assert np.max(np.abs([float(a[col]) for a in rows]-values))<1.e-11
            for pr in table:
                p.select_option('#rvProfile',pr['key'])
                if k=='q':
                    assert abs(float(scope('#jSummary strong').nth(2).inner_text())-float(pr['capped_mean']))<=.0000051
        if not early:
            pick('cross')
            raw={ (mode,r['key'],r['case']):r for mode,group in [('S4','factorial'),('G19','feedback_cross')] for r in readtab(RES/group/'paired.csv') }
            cases={q['case']:q for q in readtab(RES/'factorial/cases.csv')}
            if scope('#cvSolver button').count():
                fixed={(r['control'],r['key'],r['case']):r for d in ['factorial','feedback_cross'] for r in readtab(RES/'solver_review/analysis'/(d+'.csv'))}
                for a in ['P','Q']:
                    p.click('#cvArm [data-key="%s"]'%a)
                    data=records('#evidenceCsv',p)
                    assert len(data)==1056
                    for e in data:
                        k=e['controller'],e['model'],e['case']
                        rr={**raw[k],**fixed[k]}
                        assert e['solver']=='fixed' and int(e['flagged'])==int(rr['flagged']=='True')
                        assert int(e['pass_at_limit'])==int(rr['qualified']=='True')
                        for z in ['box_published','box_local','disk_published','disk_local','box_cost','disk_cost','peak']:
                            assert float(e[z])==float(rr[z])
                    check[a+'_fixed']=sum(int(x['pass_at_limit'])for x in data)
                p.click('#cvSolver [data-key="native"]')
            for a in ['P','Q']:
                p.click('#cvArm [data-key="%s"]'%a)
                for limit in [88,120,165,100]:
                    p.eval_on_selector('#cvLimit',"(q,v)=>{q.value=v;q.dispatchEvent(new Event('input'))}",limit)
                    rows=records('#evidenceCsv',p)
                    assert len(rows)==1056
                    combos={}
                    for d in rows:
                        src=raw[d['controller'],d['model'],d['case']]
                        passed=src['complete']=='True' and src['matched']=='True' and not int(src['nonconv']) and float(src['peak'])<=limit
                        assert d['case'][0]==a and int(d['pass_at_limit'])==passed and int(d['limit_MPa'])==limit
                        assert float(d['traction'])==float(cases[d['case']]['traction'])
                        for m in ['box_published','box_local','disk_published','disk_local','box_cost','disk_cost','peak']:assert float(d[m])==float(src[m])
                        if limit==100:assert passed==(src['qualified']=='True')
                        if d['case'][1:]!='00':combos.setdefault(d['model'],[0,0])[int(d['controller']=='G19')]+=passed
                    for k,q in combos.items():assert scope('#cvBoard [data-model="'+k+'"]').inner_text()==f'{q[0]} → {q[1]}'
                    check[a+str(limit)]=np.sum(list(combos.values()),axis=0).tolist()
                p.click('#cvBoard [data-model="NR30-C2"]');p.click('#cvStrip [data-key="27"]')
                assert a+'27' in scope('#cvTitle').inner_text()
                save('cross_'+a)
        pick('matrix')
        assert len(records('#evidenceCsv',p))==108
        assert not errors and not web and scope('#fault').is_hidden(),(errors,web)
    check.update(seconds=time.perf_counter()-t,errors=errors,http=web,early=early)
    print(check)
    if not early:writej(LOG/'offline_review_test.json',check)
if __name__=='__main__':run('--early' in sys.argv)