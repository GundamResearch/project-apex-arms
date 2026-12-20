"""Acceptance on ordinary extracted files, measuring CSS width and full export content."""
from press_accept import *
import io,csv,base64
def verify():
    error=[];results={};t0=time.time()
    with browser(1460,990)as p:
        load(p,'forces.html',error)
        p.wait_for_selector('body[data-loaded="yes"]')
        def check_links():
            for href in p.eval_on_selector_all('a[href]','a=>a.map(e=>e.href)'):
                parts=urlparse(href)
                if parts.scheme=='https':continue
                path=Path(url2pathname(parts.path))
                if PROOF and not path.exists():continue
                assert parts.scheme=='file'and path.resolve().is_relative_to(PUB.resolve())and path.is_file(),href
                if not PROOF and parts.fragment:assert ('id="'+unquote(parts.fragment)+'"')in path.read_text('utf8')
        check_links()
        def values():return [float(label(p,s).split()[0])for s in ('#left','#right')]
        def toggle(kind,j):p.locator(f'button[data-{kind}="{j}"]').click()
        def exported():
            with p.expect_download()as dl:p.locator('#download').click()
            files=dl.value
            return list(csv.DictReader(io.StringIO(files.path().read_text('utf-8-sig'))))
        assert values()==[110.96,95.83],values()
        shot(p,'forces_default')
        toggle('scale',0);assert values()==[97.28,104.41],values()
        toggle('twist',0)
        y=values()
        toggle('scale',100)
        assert all(a>=b for a,b in zip(values(),y))
        for mode in [0,1,-1]:
            toggle('twist',mode)
            series=exported()
            assert len(series)==800 and all(int(q['torque_scale'])==mode for q in series)
            if not mode:assert not any(float(q['T_Nm'])for q in series)
            for i in range(0,len(series),2):
                k,h=series[i:i+2]
                assert abs(float(k['time_s'])-(i*.0025+.00005))<1.e-9
                assert [k['shape'],h['shape']]==['F27','X31']
                assert all(k[s]==h[s]for s in ['load_source','Fz_N','Mx_Nm','My_Nm','T_Nm','Vx_N','Vy_N'])
        results['duel_export']=2400
        toggle('twist',1)
        go(p,'#view')
        views=[]
        for k in ('face','bone','slice'):
            key(p,'#view',k)
            views.append(digest(p.locator('#solid').screenshot()))
        assert len(set(views))==3
        p.locator('#prev').click();before=p.input_value('#seek');p.locator('#next').click()
        assert int(p.input_value('#seek'))==int(before)+1
        p.locator('#play').click()
        p.wait_for_function('v=>document.querySelector("#seek").value!==v',arg=str(int(before)+1))
        p.locator('#play').click();p.locator('#jump').click()
        pairs=p.locator('#body option').evaluate_all('opts=>opts.map(e=>e.value)')
        assert len(pairs)==13
        for i,k in enumerate(pairs):
            p.select_option('#body',k)
            p.select_option('#loc',str(i%4))
            p.select_option('#load','own'if i%2 else 'shared')
            p.select_option('#contact','box'if i%3 else 'disk')
            assert min(values())>0 and max(values())<2000,values()
        p.select_option('#load','manual')
        setvalue(p,'#angle',66.04)
        dump=exported()
        assert len(dump)==2 and all(float(q['Vx_N'])==40000 and float(q['Vy_N'])==90000 for q in dump)
        p.locator('#reenact').click();assert values()==[110.96,95.83]
        assert p.locator('#trail button').count()==96
        for i in [0,4,13,31,51,95]:
            p.locator('#trail button').nth(i).click()
            assert p.locator('#trail button[aria-pressed=true]').count()==3
        results['choices']=len(pairs)
        series=p.locator('#gwhich option').evaluate_all('opts=>opts.map(e=>e.value)')
        assert len(series)==3 or PROOF
        checked=0
        for name in series:
            p.select_option('#gwhich',name)
            n,b=name.split('_')
            with (PUB/'data'/(n+'_cases.csv')).open(encoding='utf-8-sig')as f:
                rows={(r['arm'],r['case']):r for r in csv.DictReader(f)if r['window']=='2'and r['arm']in 'KV'and r.get('body','X31')==b}
            assert len(rows)==64
            for mode in 'KV':
                toggle('gait',mode)
                for c in sorted(k[1]for k in rows if k[0]==mode):
                    p.select_option('#gcase',c)
                    r=rows[mode,c]
                    observed=[float(t.replace('−','-').strip('%'))for t in p.locator('#gspace b').all_text_contents()]
                    exp=[(float(r[k])-1)*100 for k in ('thigh_box','thigh_disk','shank_box','shank_disk')]
                    assert len(observed)==4 and max(abs(x-y)for x,y in zip(observed,exp))<.005001,(name,c,mode,observed,exp)
                    assert max(abs(v)for v in exp)<=50.00001,'display range'
                    checked+=4
        results['gait_values']=checked
        with (PUB/'data/47_choice.csv').open(encoding='utf-8-sig')as f:duo=list(csv.DictReader(f))
        assert len(duo)==p.locator('#duoCells button').count()==32
        assert p.locator('#duoCells button.r').count()==sum(int(x['worst_R'])for x in duo)==32
        assert p.locator('#duoCells button[aria-pressed=true]').count()==1
        p.locator('[data-policy=mixed]').click()
        assert p.locator('#duoCells button.r').count()==9
        for w in range(101):
            flags=p.locator('#pWeight').evaluate("""(x,w)=>{x.value=w;x.dispatchEvent(new Event('input'));return [...document.querySelectorAll('#duoCells button')].map(b=>b.className==='r')}""",w)
            assert flags==[float(r['w_V'])<w/100 for r in duo],w
        p.locator('#pWeight').fill("50")
        for r in duo:
            p.locator('#pair'+r['case']).click()
            row=p.locator('#duoDetails .dItem').last.locator('span').all_text_contents()
            assert len(row)==3
            for i,b in enumerate(('R25','X31')):
                assert abs(float(row[i+1])-(float(r['K_'+b])+float(r['V_'+b]))*.5)<.005001
        p.locator('#decision').screenshot(path=str(CACHE/'duo47.png'))
        p.locator('[data-policy=max]').click()
        assert p.locator('#duoCells button.r').count()==32
        results['duel_settings']=len(duo);results['duel_flags']=101*len(duo)
        check_links()
        for w in [1540,1140,960,760,420,375,320]:sized(p,w)
        p.goto((PUB/'forces-zh.html').as_uri())
        p.wait_for_selector('body[data-loaded="yes"]')
        assert p.locator('html').get_attribute('lang')=='zh-CN'
        assert values()==[110.96,95.83]
        for w in [320,375,420,768,920,1460]:
            sized(p,w)
            if w in [375,1460]:shot(p,'forces_zh'+str(w))
        p.locator('#lang').click()
        assert p.locator('html').get_attribute('lang')=='en'
        assert not error,error
    results.update(seconds=time.time()-t0,errors=error,web_sha=digest((PUB/'web/solid.js').read_bytes()))
    writej(LOG/('forces_web_pre.json'if PROOF else 'forces_web.json'),results)
    print(results)
if __name__=='__main__':verify()
