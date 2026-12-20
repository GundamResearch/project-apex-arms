from web_lab import *
from common import readtab,RES
from nodes_data import stream
import numpy as np
def main():
    with browser(1450,1000)as page:
        errors,net=load(page);js=page.evaluate
        def click(k,v):page.click('#'+k+' [data-key="'+v+'"]')
        def choose(k,v):page.select_option('#np'+k,str(v))
        def pick(v):page.click('#npButtons [data-arm="'+v+'"]')
        def dl(k):
            with page.expect_download()as f:page.click('#'+k)
            with f.value.path().open(encoding='utf-8-sig',newline='')as fp:q=list(csv.DictReader(fp))
            f.value.delete();return q
        page.click('[data-tab="evidence"]');click('studyNav','nodes')
        page.wait_for_selector('#npCurve')
        if errors:raise ValueError(errors)
        shot(page,'nodes',True)
        assert '3.6035'in page.inner_text('#npDetail') and '10.0001'in page.inner_text('#npDetail')
        actual=dl('evidenceCsv')
        expected=readtab(RES/'solver_review/analysis/nodes_rows.csv')
        assert len(actual)==len(expected)==1540 and len({r['trace']for r in actual})==871
        for x,y in zip(actual,expected):
            assert x['repaired']==y['repaired'].lower() and x['trace']==y['trace']and abs(float(x['peak'])-float(y['peak']))<1.e-9
        def widths(name):
            for w in [1280,932,790,540,390,360,320]:
                page.set_viewport_size({'width':w,'height':896});page.wait_for_timeout(130)
                if w in [1280,390]:shot(page,'np_'+name+str(w),True)
                assert js('()=>document.documentElement.scrollWidth<=innerWidth+1'),(name,w)
            page.set_viewport_size({'width':1450,'height':1000})
        # Exercise all 1540 states from the GUI via the real change event dispatch.
        n=js("""(rows)=>{
            let did=0;
            function click(k,v){$(k).querySelector('[data-key="'+v+'"]').click()}
            function pick(k,v){const e=$('np'+k);if(e.disabled)return;if(e.value!==String(v)){e.value=v;e.dispatchEvent(new Event('change'))}}
            for(const a of rows){
                if($('npMode').querySelector('[aria-pressed="true"]').dataset.key!==a.mode)click('npMode',a.mode);
                pick('Ctrl',a.control);pick('Animal',a.key);pick('Ground',a.contact);pick('Axis',a.axis);pick('Step',a.us);
                if($('npButtons').querySelector('[aria-pressed="true"]').dataset.arm!==a.arm)$('npButtons').querySelector('[data-arm="'+a.arm+'"]').click();
                click('npFix',a.repaired==='true'?'patched':'native');
                const s=$('npDetail').innerText;
                if(!s.includes(fmt(Number(a.peak),3))||!s.includes(fmt(Number(a.time_s),4)))throw Error(JSON.stringify([did,a,s]));
                did++;
            }
            return did;
        }""",actual)
        click('npMode','source');pick('R');click('npFix','patched')
        choose('Compare','native')
        traces=dl('npCsv')
        assert len(traces)>1500
        vals=np.array([[float(j)for j in list(x.values())[-6:]]for x in traces])
        refs=np.vstack([stream(next(r['trace']for r in expected if r['mode']=='source'and r['arm']=='R'and r['control']=='S4'and r['repaired']==k))for k in ['True','False']])
        assert np.array_equal(vals,refs.astype('f4'))
        page.focus('#npRange');page.keyboard.press('End')
        assert '已停止'in page.inner_text('#npNow')
        widths('reverse')
        click('npMode','hinge');choose('Animal','Stan-H0');choose('Step',50)
        pick('D');choose('Ground','disk');choose('Axis','published');click('npMetric','load')
        widths('hinge')
        click('npMode','free');choose('Ctrl','G19');click('npMetric','height')
        shot(page,'np_free',True)
        assert not errors and not net,(errors,net)
        res=dict(states=n,curves=871,trace_values=vals.size,rows=len(actual),net=net)
        writej(LOG/'web_nodes.json',res);print(res)
if __name__=='__main__':main()
