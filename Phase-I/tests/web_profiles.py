from web_lab import *
from common import readtab
def main():
    with browser(1450,1030)as page:
        errors,net=load(page);js=page.evaluate
        def click(k,v):page.click('#'+k+' [data-key="'+v+'"]')
        def dl(k):
            with page.expect_download()as d:page.click('#'+k)
            with d.value.path().open(encoding='utf-8-sig',newline='')as fp:q=list(csv.DictReader(fp))
            d.value.delete();return q
        page.click('[data-tab="pool"]')
        page.wait_for_function("()=>S.view.isPool")
        page.click('#openProfiles')
        page.wait_for_selector('#pfResult tbody tr')
        assert js('()=>$("pfA").length')==176
        shot(page,'pf_home',True)
        assert js("()=>S.view.flat||S.view.scene.getObjectByName('pairedProfile').children.length===21")
        def match(el,source):
            x=dl(el);y=readtab(ROOT/'reports/档案'/source)
            y={a['id']:a for a in y}
            assert len(x)==len(y)==176
            for row in x:
                for k,v in y[row['id']].items():
                    if k!='id':assert abs(float(row[k])-float(v))<1e-10,(k,v,row[k])
            return len(y)
        match('pfCsv','overview.csv')
        match('pfCsv','parameters.csv')
        for i in range(7):
            page.select_option('#pfSample',str(i))
            assert 'NaN'not in page.inner_text('#profiles')
        page.select_option('#pfSample','5')
        shot(page,'pf_trial',True)
        assert '99.78'in page.inner_text('#pfResult') and '17.400'in page.inner_text('#pfResult')
        click('pfTissue','2')
        assert '187.36'in page.inner_text('#pfBars')
        trial=dl('pfPair')
        assert len(trial)==18 and abs(sum(float(v['mineral_kg'])for v in trial[:9])-1026.)<1e-7
        page.click('#pfSwap')
        if not js('()=>S.view.flat'):
            for v in ['side','oblique','over','front']:click('pfView',v)
            page.click('#pfOverlay')
            assert js("()=>!S.view.scene.getObjectByName('pairedProfile')")
            page.click('#pfOverlay')
        for v in ['body','tensor','params','trial','proxy']:click('pfSwitch',v)
        click('pfView','side')
        page.select_option('#pfSample','2')
        for n in [1230,1100,940,740,560,390,320]:
            page.set_viewport_size({'width':n,'height':890});page.wait_for_timeout(130)
            assert js('()=>document.documentElement.scrollWidth<=innerWidth+1'),n
            if n in [390,1230]:shot(page,'pf_'+str(n),True)
        page.set_viewport_size({'width':1450,'height':1030})
        page.select_option('#pfA','RC3B-T2');page.click('#pfJaw')
        page.wait_for_function("()=>DentalArc.snapshot.visible&&DentalArc.snapshot.id==='T2'")
        assert js("()=>!S.view.scene.getObjectByName('pairedProfile')")
        page.click('[data-tab="gait"]')
        page.wait_for_function("()=>S.view.host.id==='viewer'&&!S.view.isPool&&S.view.layers.visible")
        page.click('[data-tab="pool"]');page.click('#openProfiles');page.click('#pfBack')
        page.wait_for_function("()=>S.view.isPool&&S.view.host.id==='poolScene'&&!S.view.scene.getObjectByName('pairedProfile')")
        assert not errors and not net,(errors,net)
        x=dict(n=176,measures=25,parameters=30,pairs=len(trial),presets=7,widths=7,network=net)
        writej(LOG/'web_profiles.json',x);print(x)
if __name__=='__main__':main()
