from web_lab import *
from common import readtab,RES
def main():
    with browser(1440,990)as page:
        errors,net=load(page);js=page.evaluate
        def click(id,key):page.click('#'+id+' [data-key="'+key+'"]')
        page.click('[data-tab="evidence"]');click('studyNav','integrated')
        page.wait_for_selector('#jxMap button')
        shot(page,'joint',True)
        def dl(selector,count):
            with page.expect_download()as f:page.click(selector)
            with f.value.path().open(encoding='utf-8-sig',newline='')as fp:q=list(csv.DictReader(fp))
            assert len(q)==count,(count,len(q))
            f.value.delete();return q
        def widths(name):
            for w in [1280,932,790,540,390,360,320]:
                page.set_viewport_size({'width':w,'height':884});page.wait_for_timeout(130)
                if w in [1280,390]:shot(page,'joint_'+name+str(w),True)
                assert js('()=>document.documentElement.scrollWidth<=innerWidth+1'),(name,w)
            page.set_viewport_size({'width':1440,'height':990})
        def check_patched(rows,ref):
            v=lambda x:(x['control'],x['case'],x['key'])
            ref={v(x):x for x in readtab(RES/'solver_review/analysis'/ref)}
            assert len(ref)==len(rows)
            for x in rows:
                y=ref[v(x)]
                assert x['strict']==y['strict'].lower() and abs(float(x['peak'])-float(y['peak']))<1.e-9
                assert x['flagged']==y['flagged'].lower()
        check_patched(dl('#evidenceCsv',560),'joint.csv')
        click('jxSolver','native')
        j=readtab(RES/'final_cross/joint.csv')
        for a in 'PQ':
            click('jxZone',a)
            for c in ['S4','G19']:
                click('jxCtrl',c)
                r=[q for q in j if q['arm']==a and q['control']==c]
                actual=js("""()=>many('#jxMap [data-subject]').map(e=>[e.dataset.subject,e.className,Number(e.title.split(' · ').at(-1).split(' ')[0])])""")
                assert len(actual)==140
                for k,t,v in actual:
                    x=next(q for q in r if q['key']==k)
                    expected=next((s for l,s in [('joint_strict','success'),('allowed','nominee'),('strict','stance'),('front','front'),('comparable','ordinary')] if x[l]=='True'),'lost')
                    assert t==expected and abs(float(x['peak'])-v)<.005001,(x,v,t)
        click('jxCtrl','S4');click('jxZone','P')
        widths('grid')
        selected=dl('#evidenceCsv',560)
        assert all(x['key']==y['key'] and abs(float(x['peak'])-float(y['peak']))<1.e-9 for x,y in zip(selected,j))
        page.click('#jxMove');page.wait_for_function("()=>S.tab==='gait'&&S.id==='RC3B'&&S.test==='S4_box'&&$('busy').hidden",timeout=28000)
        page.click('[data-tab="evidence"]');click('studyNav','integrated')
        page.wait_for_selector('#jxBite')
        page.click('[data-subject="RC5A-C2"]');page.click('#jxBite')
        page.wait_for_function("()=>DentalArc.snapshot.visible&&DentalArc.snapshot.id==='C2'")
        page.click('[data-tab="evidence"]');click('studyNav','integrated')
        click('jxMode','confirm');shot(page,'joint_trial',True);widths('trial')
        for a in 'PQ':
            click('jxZone',a)
            for c in ['S4','G19']:
                click('jxCtrl',c)
                assert page.locator('#jxBench button').count()==64
                page.locator(f'#jxBench button[data-id="{a}31"]').last.click()
                assert page.inner_text('#jxTrial').startswith(a+'31')
        trial=dl('#evidenceCsv',256)
        click('jxSolver','patched')
        trial=dl('#evidenceCsv',256)
        check_patched(trial,'joint_check.csv')
        assert sum(x['strict']=='true' for x in trial)==9
        click('jxMode','limits');shot(page,'joint_surface',True);widths('surface')
        x=dl('#jxSurfaceCsv',24563);y=readtab(RES/'opening/response.csv')
        delta=max(max(abs(float(r[k])-float(q[z]))for k,z in [('Q_raw','raw'),('Q_adjusted','adjusted'),('survival','survive'),('strain','strain'),('cap','cap'),('adjusted_above','above')])for r,q in zip(x,y))
        assert delta<1.e-12
        assert '1.0006101'in page.inner_text('#jxStats')
        page.focus('#jxMap2');page.keyboard.press('ArrowLeft');page.keyboard.press('ArrowLeft')
        assert '没有超过'in page.inner_text('#jxStats')
        click('jxCalc','raw');page.click('#jxReset')
        dl('#evidenceCsv',121)
        page.click('#jxDental');page.wait_for_function("()=>DentalArc.snapshot.visible&&DentalArc.snapshot.id==='T2'")
        assert not errors and not net,(errors,net)
        s=dict(combinations=len(selected),repaired_grid=560,repaired_trials=256,retest=len(trial),response=len(x),max_error=delta,web=net)
        writej(LOG/'web_integrated.json',s);print(s)
if __name__=='__main__':main()
