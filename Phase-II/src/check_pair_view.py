"""Exercise both languages, all 12 settings, every treatment row and downloaded difference."""
from lab_preview import Launch,ART
from io_apex import *
import sys,math,io,gzip,statistics,re
from urllib.parse import unquote,urlsplit
from collections import Counter
Q=OUT/'release/qa'
def check(home,tag):
    hub=Launch()
    f=home/'guide/pairs.html'
    p=hub.tab(1280,865)
    p.set_default_timeout(10000)
    source=home/'results/release/arm_audit'
    with gzip.open(source/'sums.csv.gz','rt',encoding='utf8') as raw:
        z={(int(t['setting']),int(t['rep']),int(t['contact'])):t for t in csv.DictReader(raw)}
    assert len(z)==3072
    report=get(source/'scores.json')
    assert get(source/'source.json')['sums']==sha(source/'sums.csv.gz')
    blocks={(t['outcome'],int(t['cell'])):t for t in readcsv(source/'blocks.csv')}
    err=[];links=[]
    def test(u,x):
        if x is None:assert u=='',u;return
        err.append(abs(float(u)-x)/max(1.,abs(x)))
        assert err[-1]<2e-14,(u,x)
    try:
        p.goto(f.as_uri()+'?lang=zh')
        assert p.locator('#seed').inner_text().endswith('458459383')
        assert p.locator('#answer').inner_text()=='两者都增长'
        assert '#'+p.locator('html').get_attribute('lang')=='#zh-CN'
        n=p.locator('#legend b').all_inner_texts()
        assert n==['856','492','64','63','61','1,536'],n
        for k in [0,1,2,3,4,-1]:
            p.locator(f'button[data-filter="{k}"]').click()
            assert int(p.locator('#which').get_attribute('max'))==int(n[k].replace(',',''))-1
            rid=p.locator('#pair').inner_text()
            p.locator('#next').click()
            assert p.locator('#pair').inner_text()!=rid
            p.locator('#prev').click()
            assert p.locator('#pair').inner_text()==rid
            if k==4:assert '—' in p.locator('#detail').inner_text()
        p.locator('#cloud').click(position={'x':100,'y':120})
        s=p.locator('#seed').inner_text().split()[-1]
        p.locator('#lang').click()
        p.wait_for_selector('html[lang=en]')
        assert p.locator('#seed').inner_text().endswith(s)
        done=0;exports=[]
        for value in [int(x) for x in p.locator('#cell option').evaluate_all('a=>a.map(t=>t.value)')]:
            p.select_option('#cell',str(value))
            facts=p.locator('.fact strong').all_inner_texts()
            for idx,k in enumerate(('L','absolute')):
                x=blocks[k,value] if value else report['statistics'][k]
                assert int(facts[0].replace(',',''))==int(x['n'])
                assert facts[1+idx].replace('−','-')==format(float(x['delta']),'+.5f')
                msg=p.locator('#bounds h3').nth(idx).locator('..').inner_text().replace('−','-')
                for kind in ['lower','upper','tie_low','tie_high']:assert format(float(x[kind]),'+.5f') in msg,(msg,kind)
            with p.expect_download() as wait:p.locator('#csv').click()
            item=wait.value;assert item.failure() is None
            data=list(csv.DictReader(io.StringIO(item.path().read_text(encoding='utf8'))))
            assert len(data)==(128 if value else 1536)
            assert len(data)==len({(r['cell'],r['rep']) for r in data})
            if value:assert all(int(r['cell'])==value for r in data)
            for row in data:
                measured={k:[] for k in ('L','U')}
                for status,label in [(1,'on'),(0,'off')]:
                    raw=z[int(row['cell']),int(row['rep']),status]
                    for k in ('seed','food','regime'):assert row[k]==raw[k]
                    n=float(raw['n'])
                    test(row[label+'_adults'],n);test(row[label+'_recruits'],int(raw['end']))
                    for term,original in [('mean_kg','kg_body'),('L','L'),('U','absolute')]:
                        answer=float(raw[original])/n if n else None
                        test(row[label+'_'+term],answer)
                        if term in measured:measured[term].append(answer)
                for k,(a,b) in measured.items():
                    test(row['delta_'+k],None if a is None or b is None else a-b)
                done+=1
            exports.append(dict(setting=value,lines=len(data)))
        for w in [320,390,768,805,920,1024,1280,1512]:
            p.set_viewport_size(dict(width=w,height=860))
            dx=p.evaluate('document.documentElement.scrollWidth-innerWidth')
            assert dx<=1,(w,dx)
        for url in p.locator('a[href]').evaluate_all("es=>es.map(x=>x.href)"):
            h=urlsplit(url)
            a=Path(unquote(h.path).lstrip('/')) if os.name=='nt' else Path(unquote(h.path))
            assert a.is_file(),url
            links.append(a.name)
        nonlocalreq=[s for s in hub.resources if not s.startswith(('file:','blob:','data:','about:'))]
        assert not hub.alarms and not hub.requests and not nonlocalreq,(hub.alarms,hub.requests[:2],nonlocalreq[:2])
        rep=dict(edge=hub.browser.version,sha256=sha(source/'sums.csv.gz'),treatments=3072,pairs=1536,with_both=1475,
            exports=exports,checked_lines=done,numeric_fields=len(err),max_scaled_error=max(err),links=links,network=0,
            canvas=True,locales=2,filters=6,widths=8)
        put(Q/('pairs_'+tag+'.json'),rep)
        print('PASS',tag,'input 3072 / exported 1536 pairs plus 12 setting splits',len(err),'fields, maximum error',max(err))
    finally:hub.close()
if __name__=='__main__':
    k=sys.argv[1]
    home=ROOT if k=='local' else Path(os.environ['APEX_WORK'])/'tmp'/('移动验收 '+k)/('APEX Arms' if len(sys.argv)>2 else 'APEX Review')
    check(home,k+('_short' if len(sys.argv)>2 else ''))
