from web_lab import *
from common import readtab,RES
import math
def main():
    with browser(1480,938) as page:
        errors,net=load(page);js=page.evaluate
        page.click('[data-tab="jaw"]');page.select_option('#jAnimal','T2')
        def ready(k):
            page.wait_for_function("k=>DentalArc.snapshot.visible&&DentalArc.snapshot.id===k",arg=k,timeout=22000)
        ready('T2');shot(page,'dental',True)
        page.click('#jside');shot(page,'dental_side',True)
        page.click('#jtop');shot(page,'dental_top',True)
        page.click('#jdiag')
        values=readtab(RES/'final_cross/dental_probes.csv')
        result=js("""R=>R.map(r=>{let x=Jaw.calc(r.id,r.task,r.mode,+r.gap,.08,+r.speed);return [x.value,x.theta,x.maximum,x.pressure]})""",values)
        assert len(result)==28*3*3*3*2
        dif=[max(abs(float(r[k])-y[i]) for r,y in zip(values,result)) for i,k in enumerate(['force_N','theta','max_strain','pressure'])]
        assert max(dif)<1.e-6,dif
        ids=list(dict.fromkeys(r['id']for r in values))
        pmax=0.
        for k in ids:
            page.select_option('#jAnimal',k);ready(k)
            d=js("""()=>{
               const u=DentalArc.snapshot,all=[];
               for(let t of ['M5','hinge095','hip475']){
                 $('jTask').value=t;$('jTask').onchange({target:$('jTask')});
                 for(let g of [15,26,40]){
                   $('jGap').value=g;$('jGap').oninput({target:$('jGap')});
                   all.push(Math.abs(u.seat[0].p.position.distanceTo(u.seat[1].p.position)-g/100))
                 }
               }
               return {d:Math.max(...all),n:u.geometry.n,m5:u.geometry.stations[4],expected:u.geometry.lever,ok:!S.view.skeleton.visible&&u.root.visible&&u.top.rotation.y===-u.bottom.rotation.y};
            }""")
            assert d['ok'] and abs(d['m5']-d['expected'])<1.e-9 and d['n'] in range(9,17)
            pmax=max(pmax,d['d'])
        assert pmax<1e-9
        page.select_option('#jAnimal','T2');ready('T2');page.click('#jReset')
        assert page.inner_text('#jVal')=='17.40'
        page.select_option('#jSpeed','1');assert page.inner_text('#jVal')=='13.53'
        with page.expect_download() as download:page.click('#jCsv')
        with download.value.path().open(encoding='utf-8-sig',newline='')as h:rows=list(csv.DictReader(h))
        assert len(rows)==432 and all(r['closing_mps']=='1' for r in rows)
        for w in [1280,960,720,490,390,360,320]:
            page.set_viewport_size({'width':w,'height':875});page.wait_for_timeout(130)
            if w in [390,1280,360]:shot(page,'dental_'+str(w),True)
            assert js('()=>document.documentElement.scrollWidth<=innerWidth+1'),w
        page.click('#jArc');assert js('()=>S.view.skeleton.visible&&!DentalArc.snapshot.visible')
        page.click('#jArc');ready('T2')
        page.click('[data-tab="gait"]');assert js('()=>S.view.skeleton.visible&&!DentalArc.snapshot.visible&&S.view.floor.visible')
        assert not net and not errors,(net,errors)
        rec=dict(heads=len(ids),comparisons=len(result),absolute_err_N=dif[0],angle_rad=dif[1],strain=dif[2],pressure_MPa=dif[3],max_gap_err=pmax,csv_rows=len(rows),web=net)
        writej(LOG/'web_dental.json',rec);print(rec)
if __name__=='__main__':main()
