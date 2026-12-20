"""Read the same off-line panel exposed through the Windows entry and compare CSV to solver traces."""
from web_lab import *
from common import RES,readtab,readj,np
def run():
    t=time.perf_counter()
    R=RES/'refine'
    with browser(1500,1030)as page:
        errors,net=load(page);js=page.evaluate
        def pick(id,key):page.click('#'+id+' [data-key="'+key+'"]')
        page.click('[data-tab="evidence"]');pick('studyNav','integrated')
        pick('jxMode','refine');page.wait_for_selector('#rfCanvas')
        def read(id):
            page.wait_for_timeout(135)
            with page.expect_download()as task:page.click('#'+id)
            d=task.value
            with d.path().open(encoding='utf-8-sig',newline='')as fp:rows=list(csv.DictReader(fp))
            d.delete();return rows
        shot(page,'rf_overview',True)
        cells=read('evidenceCsv');runs=read('rfAll')
        assert len(cells)==198 and len(runs)==528
        for vs,file in [(cells,'cells'),(runs,'runs')]:
            for r,q in zip(vs,readtab(R/(file+'.csv'))+readtab(RES/'fill_p'/(file+'.csv'))):
                for k in q:
                    if q[k].lower()in ('true','false'):assert r[k]==q[k].lower()
                    elif r[k]!=q[k]:assert float(r[k])==float(q[k])
        assert page.locator('.rfCell:visible').count()==60 and page.locator('.rfCell').count()==198
        rec=js("""()=>many('.rfCell').map(r=>[r.dataset.rf,r.dataset.body,+r.dataset.us,r.className.split(' ').at(-1),+r.innerText])""")
        for c,b,u,s,v in rec:
            r=next(k for k in cells if k['case']==c and k['body']==b and int(k['us'])==u)
            state='out' if r['comparable']=='false' else 'ok' if r['strict']=='true'else 'space'if r['qualified']=='true'else'over'
            assert state==s and abs(float(r['peak'])-v)<.050001,(c,b,u,s,v,r)
        pick('rfCohort','all');assert page.locator('.rfCell:visible').count()==192
        shot(page,'rf_full',True)
        for w in [1440,1210,1120,1024,820,540,390,360,320]:
            page.set_viewport_size({'width':w,'height':921})
            page.wait_for_timeout(170)
            if w in [1120,390]:shot(page,'rf_width'+str(w),True)
            assert js('()=>document.documentElement.scrollWidth<=innerWidth+1'),w
        page.set_viewport_size({'width':1440,'height':1010})
        n=0;series=0;err=np.zeros(4)
        for name in ['RC3B','Stan']:
            for i in range(33):
                c=f'P{i:02}'
                if i<2:pick('rfCohort','all' if i else 'chosen')
                page.click(f'.rfCell[data-rf="{c}"][data-body="{name}"][data-us="25"]')
                assert page.inner_text('#rfTitle').startswith(name)and c in page.inner_text('#rfTitle')
                for law in ('box','disk'):
                    pick('rfLaw',law)
                    data=read('rfSample')
                    for us in [25,50]:
                        trial=f'{c}_{name}_{us}_{law}_local'
                        place=R if (R/'runs'/trial).exists()else RES/'fill_p'
                        with np.load(place/'runs'/trial/'sample.npz')as z:
                            m=readj(place/'runs'/trial/'meta.json')
                            expected=np.c_[z['time'],z['stress'].max(1),z['trunk'][:,2],(z['grf'][:,2]+z['grf'][:,7])/(9.81*m['mass_kg'])]
                        actual=np.array([[float(row[k])for k in ['time_s','max_MPa','trunk_z_m','vertical_BW']]for row in data if row['trial']==trial])
                        assert actual.shape==expected.shape and np.array_equal(actual[:,0],expected[:,0])
                        assert np.array_equal(actual[:,1:],expected[:,1:].astype('f4').astype('f8'))
                        err=np.maximum(err,abs(actual-expected).max(0));n+=len(actual);series+=1
        page.click('#rfP20');assert page.is_visible('#rfDeep')
        add=read('rfExportDeep')
        assert len(add)==16
        for item,ref in zip(add,readtab(RES/'edge_summary/cells.csv')):
            assert item['passed']==ref['passed'].lower() and float(item['peak'])==float(ref['peak'])
        shot(page,'rf_deep',True)
        for k in ('height','vertical','stress'):
            pick('rfMetric',k);page.focus('#rfRange');page.keyboard.press('End')
            assert '10.000' in page.inner_text('#rfT')
            page.keyboard.press('Home');assert '0.000' in page.inner_text('#rfT')
        page.locator('#rfCanvas').click(position={'x':78,'y':99});assert float(page.input_value('#rfRange'))>0
        pick('jxMode','limits');pick('jxMode','refine')
        assert not errors and not net,(errors,net)
        v=dict(single_case=len(add),cells=len(cells),solves=len(runs),traces=series,samples=n,max_abs_error=err,seconds=time.perf_counter()-t,errors=errors,http=net)
        print(v);writej(LOG/'web_refine.json',v)
if __name__=='__main__':run()