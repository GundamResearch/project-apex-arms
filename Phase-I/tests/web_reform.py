"""Recompute all nominal and holdout totals independently, and follow route playback links."""
from web_review import *
from collections import Counter
def test():
    t=time.perf_counter()
    folders={'TC':'trichannel/verification','SC':'clearance/verification','AB':'assembly','MD':'medulla','RC':'respace/validation'}
    if (RES/'tc_holdout/summary.json').is_file():folders['HO']='tc_holdout'
    if (RES/'respace_holdout/summary.json').is_file():folders['RH']='respace_holdout'
    stats={}
    with browser() as p:
        errors,web=load(p)
        p.click('[data-tab="evidence"]');p.click('#studyNav [data-key=reform]')
        p.wait_for_selector('#rfSummary')
        def read():return [int(s.split('/')[0]) for s in p.locator('#rfSummary strong').all_inner_texts()]
        assert read()==[8,8,8],read()
        shot(p,'reform')
        p.click('#rfMain [data-clip*="disk"]')
        p.wait_for_function("()=>Routes.inspect().current==='MD3TC5-H0_disk085_S4' && Routes.inspect().j===2")
        shot(p,'triple')
        p.click('[data-tab="evidence"]')
        for k,f in folders.items():
            p.select_option('#rfStage',k);p.click('#rfReset')
            rows=readtab(RES/f/('paired.csv' if k in ('HO','RH') else 'validation.csv'))
            motion=sum(s['qualified']=='True' for s in rows)
            clean=sum(s['qualified']==s['no_new']=='True' for s in rows)
            good=sum(s['stable']=='True' if k in ('HO','RH') else s['qualified']==s['no_worsening']=='True' for s in rows)
            if k in ('RC','RH'):
                assert read()[2]==sum(a['strict']=='True' for a in rows)
                p.uncheck('#rfStrict')
            assert read()==[motion,clean,good],(k,read())
            d=records('#evidenceCsv',p)
            assert len(d)==len(rows)
            for a,b in zip(rows,d):
                for fld in ('key','control','case'):assert a[fld]==b[fld]
                assert float(a['peak'])==float(b['peak'])
            p.check('#rfStrict')
            st=read()[2]
            if k in ('HO','RH'):
                obstructed={(r['key'],r['control'],r['case']) for r in readtab(RES/f/'routes.csv') if int(r['lost_clearance'])}
                assert st==sum(s['stable']=='True' and (s['key'],s['control'],s['case']) not in obstructed for s in rows)
            else:
                assert st==sum(s['qualified']==s['no_worsening']=='True' and max(int(s[g+'_lost_positive_clearance_frames']) for g in ('box','disk'))==0 for s in rows)
            p.uncheck('#rfStrict')
            for mm in [0,2.9,3,4.9,7,35]:
                p.eval_on_selector('#rfDepth',"(q,v)=>{q.value=v;q.dispatchEvent(new Event('input'))}",mm)
                def depth(r):return float(r['worst_mm']) if k in ('HO','RH') else max(float(r[g+'_maximum_extra_depth_mm']) for g in ('box','disk'))
                assert read()[2]==sum(s['qualified']==s['no_new']=='True' and depth(s)<=mm for s in rows),(k,mm,read())
            p.click('#rfReset')
            if k=='MD':
                for v in ['all','zero','mid']:p.select_option('#rfInertia',v)
            if k in ('HO','RH'):
                p.click('#rfArm [data-key=Q]');p.click('#rfControl [data-key=G19]');p.click('#rfSelect [data-index="24"]');shot(p,'fresh')
            stats[k]=dict(n=len(rows),motion=motion,no_new=clean,pass_all=good,no_lost=st)
            p.locator('#rfList [data-code]').last.click()
            p.evaluate('window.scrollTo(0,0)')
            for w in [320,390,740,1076,1380]:
                p.set_viewport_size(dict(width=w,height=892));p.wait_for_timeout(75)
                assert p.evaluate("document.documentElement.scrollWidth")<=w+1,(k,w)
                if k=='TC' and w==390:shot(p,'tcsmall',True)
            print(k,stats[k])
        assert not web and not errors
        writej(LOG/'offline_reform_test.json',dict(checks=stats,errors=errors,outbound=web,seconds=time.perf_counter()-t))
if __name__=='__main__':test()