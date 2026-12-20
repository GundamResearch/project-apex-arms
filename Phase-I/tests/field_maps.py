"""End-to-end numerical test for file:// stress maps. Compare exported tables at all readout settings."""
from press_accept import *
import csv,io
def rows(file):
    with open(PUB/'data'/file,'r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def run():
    errors=[];reference={}
    for filename,mode in [('R18_pairs.csv',None),('Slide19_pairs.csv',1),('Area19_pairs.csv',2)]:
        for r in rows(filename):
            if mode==2 and r['measure']!='square':continue
            m=mode if mode is not None else (0 if r['readout']=='point'else 3)
            xy=(r['body'],r['pitch'],m,r['case']);assert xy not in reference
            reference[xy]=r
    assert len(reference)==1536
    for r in rows('Span20_pairs.csv'):
        h=r['pitch_mm'];w=float(r['width_mm'])
        if w==0 or w==2.5:continue
        idx=(r['body'],h,'w'+str(w),r['case'])
        assert idx not in reference
        reference[idx]=r
    assert len(reference)==2944
    summary=[];mx=0;exports=0
    with browser(1480,983)as p:
        load(p,'index.html',errors)
        p.on('console',lambda m:print('console',m.type,m.text[:110],flush=True)if m.type in ('error','warning') else None)
        p.on('pageerror',lambda e:print('JS',str(e),flush=True))
        print('Startup',errors,flush=True)
        p.set_default_timeout(14000)
        shotpx(p,'newHero');go(p,'#scale');shotpx(p,'scaleEntry')
        assert not errors,errors
        p.locator('.scaleTop').evaluate("x=>x.scrollIntoView({block:'start'})")
        shotpx(p,'scaleDesk')
        assert label(p,'#lowerCount')=='0'
        p.locator('#scaleFlip').click();assert label(p,'#lowerCount')=='64'
        p.locator('#scaleDots [data-case="Q30"]').click()
        p.locator('#scaleRows [data-test="2"]').click()
        p.locator('.scaleTop').evaluate("x=>x.scrollIntoView({block:'start'})")
        shotpx(p,'scaleSlide')
        assert label(p,'#scaleTitle')=='Q30 / Shank · box'
        for w in [320,360,390,414,680,745,820,930,1170,1480]:
            sized(p,w)
            if w in (390,745):
                go(p,'.scaleTop');shotpx(p,'scaleMob'+str(w))
                go(p,'.scaleMaps');shotpx(p,'scaleMap'+str(w))
        for b in 'BL':
            p.select_option('#scaleBuild',b)
            for h in ['0.625','1.25','2.5']:
                p.locator('#scaleRes button[data-mm="'+h+'"]').click()
                widths=[float(h)*k for k in range(1,round(5/float(h))+1)]
                assert p.locator('#widthRows button').count()==len(widths)+1
                for m in [0,1,2,3]+['w'+str(v)for v in widths if v!=2.5]:
                    if type(m)is int:p.select_option('#scaleRead',str(m))
                    else:
                        w=float(m[1:])
                        control=p.locator(f'#widthRows button[data-width="{w:g}"]')
                        control.click()
                        assert control.get_attribute('aria-pressed')=='true'
                        assert w==float(p.locator('#widthRows button[aria-pressed=true]').get_attribute('data-width'))
                        assert p.input_value('#scaleRead')=='1'
                        if b=='B'and h=='0.625'and w==.625:
                            assert int(label(p,'#lowerCount'))==24
                            go(p,'.scaleTop');shotpx(p,'spanDesk')
                    expected=sum(int(v['both']) for k,v in reference.items()if k[:3]==(b,h,m))
                    assert int(label(p,'#lowerCount'))==expected
                    print(b,h,m,expected,flush=True)
                    # A human-paced click also avoids hitting the browser's burst download limit.
                    p.wait_for_timeout(240)
                    with p.expect_download(timeout=5000)as pending:p.locator('#scaleCSV').click()
                    dl=pending.value
                    data=list(csv.DictReader(io.StringIO(dl.path().read_text('utf8'))))
                    dl.delete()
                    assert len(data)==256
                    assert len({(r['case'],r['law'],r['region']) for r in data})==256
                    for r in data:
                        assert r['build']==b and r['pitch_mm']==h
                        assert (r['width_mm']=='' if m==3 else float(r['width_mm'])==(0 if m==0 else 2.5 if m in (1,2)else float(m[1:])))
                        assert float(r['reference_s'])<=2 and float(r['test_s'])<=2
                        assert r['both_lower']==reference[b,h,m,r['case']]['both']
                    for c in {r['case']for r in data}:
                        for part in ['Thigh','Shank']:
                            ratio=max(float(r['test_MPa'])/float(r['reference_MPa'])for r in data if r['case']==c and r['region']==part)
                            mx=max(mx,abs(ratio-float(reference[b,h,m,c][part.lower()])))
                    assert mx<1.e-10
                    summary.append([b,h,m,expected])
                    exports+=len(data)
                    if m==0:
                        assert p.eval_on_selector('#scaleS',"x=>+x.dataset.maxRms>0")
                        assert p.eval_on_selector('#scaleX',"x=>+x.dataset.maxRms>0")
        p.click('#scaleReset')
        p.click('#scalePrev');assert p.input_value('#scaleCase')=='Q32'
        p.click('#scaleNext');assert p.input_value('#scaleCase')=='P01'
        assert not errors,errors
    r=dict(combinations=len(summary),tests=len(reference),exported_rows=exports,max_abs_ratio=mx,record=summary,errors=errors)
    assert r['combinations']==46 and r['exported_rows']==11776
    print(r,flush=True)
    writej(LOG/'scale_acceptance.json',r)
if __name__=='__main__':run()