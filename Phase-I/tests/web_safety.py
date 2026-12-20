"""Compare extrema and sensitivity curves exported by Edge to independent table reductions."""
from web_review import *
import collections
def test():
    t=time.perf_counter()
    info=RES/'margin'
    cases=readtab(info/'angles.csv')
    peaks=collections.defaultdict(list)
    for r in cases:peaks[(r['key']+'_'+r['control'],float(r['Hz']),float(r['angle_deg']))].append(r)
    lines={(r['key'],r['control'],r['mode'],float(r['eta'])):float(r['MPa']) for r in readtab(info/'coupling/sweep.csv')}
    counter=0;points=0
    with browser(1548,971) as p:
        errors,web=load(p)
        p.click('[data-tab="evidence"]');p.click('#studyNav [data-key="safety"]')
        p.wait_for_selector('#sfBoard button')
        shot(p,'safety');assert p.locator('#sfBoard button').count()==130
        keys=p.locator('#sfKey').evaluate("sel=>[...sel.options].map(x=>x.value)")
        for code in keys:
            p.select_option('#sfKey',code)
            for a,g in [('both','both'),('local','disk'),('published','box')]:
                p.select_option('#sfGround',g);p.select_option('#sfAxis',a)
                rows=records('#evidenceCsv',p)
                assert len(rows)==130
                for q in rows:
                    src=peaks[code,float(q['Hz']),float(q['angle_deg'])]
                    val=max([r for r in src if r['mode'] in [a,'published' if a=='both' else a,'local' if a=='both' else a] and (g=='both' or r['ground']==g)],key=lambda r:float(r['peak']))
                    assert val['shaft']==q['shaft'] and float(val['peak'])==float(q['peak_MPa']) and float(val['t'])==float(q['time_s'])
                    counter+=1
        p.select_option('#sfKey','RC3B-H0_S4')
        p.locator('#sfBoard [data-d="5"][data-f="7"]').click()
        p.click('#sfReplay')
        p.wait_for_function("()=>S.tab==='gait' && $('busy').hidden && S.id==='RC3B' && S.test==='S4_box' && S.mode==='p'")
        p.click('[data-tab="evidence"]')
        p.click('#sfChoice [data-key=both]')
        for a in ['local','published','both']:
            p.select_option('#sfAxis',a)
            out=records('#evidenceCsv',p)
            for q in out:
                assert lines[q['key'],q['control'],a,float(q['lambda'])]==float(q['peak_shank_MPa'])
                points+=1
        p.eval_on_selector('#sfEta',"(e)=>{e.value=56;e.dispatchEvent(new Event('input'))}")
        assert '0.56' in p.locator('#sfU').inner_text()
        shot(p,'coupled')
        assert points==len(lines)
        p.click('#sfChoice [data-key=fe]');p.select_option('#sfGround','both')
        v=records('#evidenceCsv',p);assert len(v)==12
        assert abs(max(float(r['p95_3']) for r in v)-float(readtab(info/'combined.csv')[-1]['p95_3']))<1.e-10
        shot(p,'reactors')
        for w in [390,320,782,855,1024,1390]:
            p.set_viewport_size(dict(width=w,height=920))
            for c in ['cut','both','fe']:
                p.click('#sfChoice [data-key='+c+']')
                p.wait_for_timeout(90)
                assert p.evaluate("document.documentElement.scrollWidth")<=w+1,(w,c)
                if w==390 and c=='cut':shot(p,'safetySmall')
        assert not web and not errors
        result=dict(checked_cells=counter,curve_samples=points,seconds=time.perf_counter()-t,errors=errors,outbound=web)
        print(result)
        writej(LOG/'offline_safety_test.json',result)
if __name__=='__main__':test()