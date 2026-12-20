"""Playwright acceptance run through the offline HTML entry point, including downloads.

Run after the data-pack checks. The browser context is kept offline, and all temporary
artifacts use the configured APEX_WORK directory. No external DOI links are activated.
"""
from lab_preview import Launch,visit,ART,snap
from io_apex import ROOT,sha,put,Path
from itertools import product
from urllib.parse import urlparse,unquote
from time import perf_counter
import json,csv,os,re,sys,math
import numpy as np, pandas as pd
OUT=ROOT/'results/reader'
PAGES=['reach','earth','lineage','learning','evidence']
def ev(page,s,args=None):return page.evaluate('()=>'+s) if args is None else page.evaluate('(q)=>'+s,args)
def screen(p,topic):
    p.wait_for_selector('body[data-loaded="'+topic+'"]',timeout=10000)
    p.wait_for_function("!document.querySelector('#bench').hasAttribute('aria-busy')",timeout=10000)
    assert not p.inner_text('#status')
def open_tab(p,topic):
    p.click('#subjects a[href="#'+topic+'"]')
    screen(p,topic)
def pick(p,selector,v):
    p.select_option('#'+selector,str(v),timeout=5000)
    screen(p,ev(p,'document.body.dataset.loaded'))
def go(p,value):
    return p.eval_on_selector('#scrub','(el,t)=>{el.value=t;el.dispatchEvent(new Event("input"));return APEX.current.clock.frame}',value)
def click(p,selector):
    p.locator(selector).click(timeout=7000)
def tog(p,id,key):
    click(p,'#'+id+' button[data-key="'+str(key)+'"]')
def language(p):
    old=p.get_attribute('html','lang')
    p.click('#lang');p.wait_for_function('x=>document.documentElement.lang!==x',arg=old)
    screen(p,p.url.split('#')[-1])
def get_csv(p,bid,downloads,count=None):
    with p.expect_download(timeout=7500) as target:click(p,'#'+bid)
    file=target.value
    assert not file.failure()
    data=Path(file.path())
    with data.open(encoding='utf-8-sig',newline='') as stream:
        lines=csv.reader(stream)
        h=next(lines)
        rows=list(lines)
    assert rows and len(set(h))==len(h),(bid,h)
    assert all(len(r)==len(h) for r in rows),(bid,len(h),len(rows[0]))
    if count is not None:assert len(rows)==count,(bid,count,len(rows))
    assert not any(v in ('NaN','undefined','Infinity','-Infinity') for row in rows for v in row)
    downloads.append(dict(id=bid,name=file.suggested_filename,rows=len(rows),columns=len(h),sha=sha(data)))
    file.delete()
    return pd.DataFrame(rows,columns=h)
def viewport(p):
    return ev(p,"""{
    const query=s=>[...document.querySelectorAll(s)];
    const errors=[];
    if(document.documentElement.scrollWidth>innerWidth+1)errors.push('global');
    if(document.querySelector('#status')?.innerText.trim())errors.push('status');
    for(const e of query('main *:not(script),header,footer')){
       if(e.offsetWidth===0||e.closest('[hidden]'))continue;
       if(e.children.length===0 && /\\b(undefined|NaN|Infinity)\\b/.test(e.innerText||''))errors.push('missing '+e.className+':'+e.innerText.substring(0,80));
       if(!e.matches('button,output,dt,dd,h1,h2,h3,.select,.interval,.query,.forest,.lead,.stage-tools,.sample-controls,.mast,.sheet,.metric'))continue;
       // Stage backgrounds intentionally bleed past the grid. Check the actual controls instead.
       const r=e.getBoundingClientRect();
       if((r.right>innerWidth+1||r.left< -1)&&!e.closest('.scroll')&&!e.matches('#ticks button'))errors.push('clipped '+e.tagName+'#'+e.id+'.'+e.className);
       if(e.scrollWidth>e.clientWidth+3 && e.clientWidth && !e.matches('.interval,.tick') && !e.closest('.scroll'))errors.push('box '+e.tagName+'#'+e.id+'.'+e.className+' '+e.scrollWidth+' vs '+e.clientWidth);
    }
    return {width:innerWidth,lang:document.documentElement.lang,tab:document.body.dataset.loaded||'credits',errors,webgl:!!window.APEX?.current?.stage?.device};
    }""")
def probes(p,d):
    choices=ev(p,"Array.from(document.querySelector('#trial').options).map(x=>x.value)")
    assert len(choices)==16
    report=[]
    for key in choices:
        pick(p,'trial',key)
        item=ev(p,'[APEX.current.record.id,APEX.current.record.sign,APEX.current.record.path.length,APEX.current.record.rock?.length||0]')
        assert key==item[0] and item[2] in (121,241),item
        for k in [0,53,120,item[2]-1]:
            assert go(p,k)==k
            v=ev(p,'APEX.current.rig.verify()')
            assert v<1.e-6,(item,k,v)
        if item[3]:
            tog(p,'mode','pitch')
            assert go(p,item[3]-1)==item[3]-1
            assert ev(p,'APEX.current.rig.verify()')<1.e-6
            if key=='axis1':get_csv(p,'downloadMotion',d,item[3])
            tog(p,'mode','load')
        report.append(item)
    for k in ['whole','hands','close']:tog(p,'views',k)
    pick(p,'trial','axis1')
    click(p,'#home');z=ev(p,'APEX.current.stage.zoom')
    click(p,'#zin');assert ev(p,'APEX.current.stage.zoom')!=z
    click(p,'#home');assert ev(p,'APEX.current.stage.zoom')==z
    go(p,120);click(p,'#next');assert ev(p,'APEX.current.clock.frame')==121
    p.focus('#scrub');p.keyboard.press('ArrowLeft');assert ev(p,'APEX.current.clock.frame')==120
    click(p,'#play');p.wait_for_function('APEX.current.clock.frame>121')
    if ev(p,'APEX.current.clock.playing'):click(p,'#play')
    assert not ev(p,'APEX.current.clock.playing')
    get_csv(p,'downloadMotion',d,241)
    click(p,'#openLive');p.wait_for_selector('#cells button')
    assert p.locator('#cells button').count()==165
    x=get_csv(p,'saveGrid',d,165)
    assert list(x.hold).count('1')==17,x.hold.value_counts()
    click(p,'#toStage');assert p.input_value('#trial')=='custom'
    assert ev(p,'APEX.current.rig.verify()')<1.e-6
    pick(p,'ctlkg',80);pick(p,'ctlratio',1)
    click(p,'#norm')
    p.focus('#ctlaxis');p.keyboard.press('End')
    p.focus('#ctlrom');p.keyboard.press('Home')
    assert ev(p,'APEX.state.reach.grid.kg')==80
    click(p,'#resetGrid')
    assert p.input_value('#ctlkg')=='60'
    language(p)
    assert ev(p,'APEX.current.record.id')=='custom'
    language(p);pick(p,'trial','axis1')
    return report
def change_case(p,r):
    if p.input_value('#scenario')!=r['label']:pick(p,'scenario',r['label'])
    pick(p,'history',r['id'])
    p.wait_for_function("v=>APEX.current.sample.r.id===v",arg=r['id'],timeout=5000)
    assert not p.inner_text('#status')
def earth(p,downloads):
    open_tab(p,'earth')
    tog(p,'viewEarth','population')
    for i in range(4):
        pick(p,'guild',i);pick(p,'region',i)
        assert go(p,60*i)==60*i
    tog(p,'viewEarth','routes');click(p,'#jump')
    tog(p,'viewEarth','test')
    click(p,'#zeroDemo')
    a=p.inner_text('#landLink')
    state=ev(p,'[APEX.current.route.map.age,APEX.state.earth.level]')
    click(p,'#zeroDemo');b=p.inner_text('#landLink')
    assert state==[5,-.01] and (a,b)==('Connected','Separated'),(state,a,b)
    for i in [-160,-120,-80,-40,-.01,0,20,40,80]:pick(p,'shore',i)
    for s in range(0,264,13):go(p,s)
    click(p,'#overlay')
    tog(p,'viewEarth','population')
    go(p,90)
    g=get_csv(p,'saveWorld',downloads,265*8)
    h=get_csv(p,'saveRoutes',downloads,264*64)
    x=g.focal.astype(int).values.reshape(265,8)
    y=h.focal_recruits.astype(int).values.reshape(264,8,8)
    np.testing.assert_array_equal(y.sum(1),x[1:])
    np.testing.assert_array_equal(x.sum(1),g.focal_total.astype(int).values[::8])
    rows=ev(p,'APEX.records.allCases()')
    assert len(rows)==80
    for idx,r in enumerate(rows):
        change_case(p,r)
        assert go(p,263)==263
        endpoint=ev(p,'Array.from(APEX.current.sample.total[264])')
        assert endpoint==r['end'],(r,endpoint)
        assert go(p,idx*3%264)==idx*3%264
        assert not p.inner_text('#status')
    change_case(p,rows[0])
    go(p,50);click(p,'#seeBody');screen(p,'lineage')
    assert ev(p,'APEX.current.clock.frame')==50
    return rows


def tree(p,d,cases):
    for k in ('arms','whole','traces'):
        tog(p,'part',k)
        if k=='arms':click(p,'#standard')
    for k in range(28):
        pick(p,'trait',k)
        assert ev(p,'APEX.current.rig.actor.k')==k
        assert int(p.get_attribute('#genes button[aria-pressed=true]','data-gene'))==k
    click(p,'#stripe button:first-of-type')
    f=int(p.get_attribute('#stripe button[aria-pressed=true]','data-founder'))
    t=int(p.input_value('#trait'))
    assert f==cases[0]['subject']['sources'][t]
    click(p,'#firstParent');assert ev(p,'APEX.current.clock.frame')==0
    tog(p,'part','whole');pick(p,'trait',19)
    get_csv(p,'exportBody',d,25)
    frame=get_csv(p,'exportActor',d,265)
    np.testing.assert_array_equal(frame.source.iloc[1:].astype(int).values,frame.slot.iloc[:-1].astype(int).values)
    for i,r in enumerate(cases):
        change_case(p,r)
        k=(19+i)%28
        pick(p,'trait',k)
        go(p,0)
        assert ev(p,'APEX.current.rig.actor.slot')==r['subject']['sources'][k]
        go(p,r['subject']['last'])
        q=ev(p,'[APEX.current.rig.world.bodies.length,APEX.current.rig.actor.slot,APEX.current.rig.world.mass]')
        assert q[0]==25 and q[1]==r['subject']['slot'] and q[2]>0
    return len(cases)
def learning(p,d,cases):
    base=pd.read_csv(ROOT/'results/ecosystem/worlds/descent/decisions/cases.csv').set_index(['case','phase'])
    open_tab(p,'learning');change_case(p,cases[0])
    pick(p,'life',0)
    go(p,6)
    click(p,'#makeChoice')
    click(p,'#offers [data-route="0"]');click(p,'#keepGoing')
    assert ev(p,'APEX.current.sample.play.result[6][0].choice===0&&APEX.current.sample.play.result[6][0].forced')
    manual=get_csv(p,'saveLife',d,48)
    assert sum(manual.manual.astype(int))==1
    click(p,'#clearChoice')
    assert ev(p,'JSON.stringify(APEX.current.sample.play.stats)===JSON.stringify(APEX.current.sample.on.stats)')
    click(p,'#walkAway');click(p,'#advance');click(p,'#goBack')
    assert ev(p,'APEX.current.sample.play.result[6][0].stage===1')
    click(p,'#resetAll')
    for key in ['off','alone','adjust','natural']:
        tog(p,'policy',key)
        if key=='adjust':
            for b in ['useGain','useKeep','usePeer']:
                p.focus('#'+b);p.keyboard.press('Home')
            assert ev(p,'APEX.current.sample.controls')==[0,0,0]
    click(p,'#different');assert ev(p,'APEX.current.clock.frame')!=6
    n=0;dif=0.
    for r in cases:
        change_case(p,r)
        for k in range(3):
            pick(p,'life',k)
            life=ev(p,"""{const v=APEX.current.sample;return [v.d.id,v.d.census,v.d.slot,...[v.on,v.off].map(x=>[x.stats.kills,x.stats.gross,x.stats.injury,x.stats.work,x.stats.value])];}""")
            b=base.loc[(r['id'],k)]
            assert life[:3]==[r['id'],b.census,b.slot]
            for j,counts in enumerate(life[3:]):
                values=[b[f'{item}_{j}'] for item in ['kill','food','injury','work','reward']]
                m=np.abs(np.subtract(counts,values))/(np.abs(values)+1)
                dif=max(dif,float(m.max()))
                assert dif<=1.e-12,(r['id'],k,m)
            n+=1
    click(p,'#linkIndividual')
    screen(p,'lineage')
    assert ev(p,'[APEX.current.rig.actor.t,APEX.current.rig.actor.slot,APEX.current.rig.actor.k]')==[int(b.census),int(b.slot),19]
    return dict(lives=n,quantities_compared=n*10,max_scaled_error=dif)
def proofs(p,d):
    open_tab(p,'evidence')
    from gallery_findings import package
    article=package()
    assert ev(p,'APX_PROOF')==article
    count=0
    for g,members in ev(p,'APEX.legends.families').items():
        tog(p,'topic',g)
        for k in members:
            if len(members)>1:pick(p,'contrastKey',k)
            data=article['data'][k]
            z=get_csv(p,'exportProof',d,len(data))
            assert z.key.tolist()==[q['id'] for q in data]
            for f,x in [('e','A_minus_B'),('a','A'),('b','B'),('lo','lo'),('hi','hi')]:
                np.testing.assert_allclose(z[x].astype(float),[v[f] for v in data],rtol=5e-14,atol=1e-15)
            for r in data:
                pick(p,'rowPick',r['id'])
                ui=ev(p,"""{const b=document.querySelector('.estimate[aria-pressed=true]');
                 return [b.dataset.ref,b.querySelector('output').innerText,document.querySelector('.effect-summary .reading').innerText];}""")
                assert r['id']==ui[0] and ui[2].startswith(ui[1])
                factor=1 if k=='shaft' else 100
                assert abs(float(ui[1])-r['e']*factor)<=.00501,(ui,r)
                count+=1
            if p.locator('#bounds').count():
                click(p,'#bounds');assert ev(p,'APEX.state.evidence.hard')
                click(p,'#bounds')
            p.focus('.estimate[aria-pressed=true]');p.keyboard.press('Home')
            assert p.input_value('#rowPick')==data[0]['id']
            p.keyboard.press('End');assert p.input_value('#rowPick')==data[-1]['id']
            click(p,'#fullTable')
            click(p,'#proofTable tbody tr:first-child button')
            assert p.input_value('#rowPick')==data[0]['id']
    return count


def variants(p,tab,lang):
    if tab=='reach':return [('views','hands'),('views','whole')]
    if tab=='earth':return [('viewEarth','test'),('viewEarth','population'),('viewEarth','routes')]
    if tab=='lineage':return [('part','arms'),('part','traces'),('part','whole')]
    if tab=='learning':return [('policy','adjust'),('policy','natural')]
    return [('topic',k) for k in ['shaft','contest','life','fertile_pair','grip']]
def local_links(p,seen):
    source=ev(p,"""Array.from(document.querySelectorAll('a[href]')).filter(a=>!a.getAttribute('href').startsWith('#')).map(a=>a.href)""")
    for l in source:
        if not l.startswith('file:'):continue
        v=urlparse(l)
        file=Path(unquote(v.path[1:] if os.name=='nt' else v.path))
        if not file.is_file():raise ValueError('Missing '+str(file))
        seen.add(file.name)
def viewport_run(a,lab,software=False,sizes=None):
    w,h=(1440,900)
    p=a.tab(w,h);p.emulate_media(reduced_motion='reduce')
    data=[];seen=set()
    if sizes is None:sizes=[(320,735),(390,844),(600,940),(780,1010),(900,790),(980,840),(1280,720),(1440,900),(1920,1080)]
    for lang in ['en','zh']:
        sel='lang='+lang+('&software' if software else '')
        visit(p,'reach',sel,lab)
        for tab in PAGES:
            if tab!='reach':open_tab(p,tab)
            assert not p.inner_text('#status')
            if tab=='reach':
                click(p,'#openLive')
                p.wait_for_selector('#cells button')
            for control,key in [('','base')]+variants(p,tab,lang):
                if control:tog(p,control,key)
                local_links(p,seen)
                for w,h in sizes:
                    p.set_viewport_size(dict(width=w,height=h))
                    p.evaluate('()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))')
                    q=viewport(p)
                    assert q['lang'].startswith(lang) and q['tab']==tab
                    d=dict(key=key,software=software)|q
                    if tab in ('reach','earth','lineage') and not software:assert q['webgl'],d
                    if software:assert not q['webgl']
                    data.append(d)
            print('viewport',lang,tab,software,len(data),sum(bool(q['errors']) for q in data),flush=True)
    p.goto(lab.with_name('about.html').resolve().as_uri()+'#atlas')
    p.wait_for_selector('#atlas')
    local_links(p,seen)
    for w,h in sizes:
        p.set_viewport_size(dict(width=w,height=h))
        data.append(dict(key='sources',software=software)|viewport(p))
    p.close()
    return dict(records=data,local_links=sorted(seen),flagged=sum(1 for q in data if q['errors']))
def test_rapid(p):
    def multi(q):
        ev(p,"""{for(let id of q){const el=document.querySelector('#scenario');
           el.value=id;el.dispatchEvent(new Event('change'));}}""",q)
    for k in ['earth','lineage','learning']:
        open_tab(p,k)
        multi(['H0','dry','damped','H','isolation'])
        p.wait_for_function('APEX.current.sample.r.label==="isolation"&&(!document.querySelector("#bench").hasAttribute("aria-busy"))')
        assert p.input_value('#history')==ev(p,'APEX.current.sample.r.id')
        multi(['off','alternative','reference'])
        open_tab(p,'evidence')
        p.wait_for_function('!document.querySelector("#bench").hasAttribute("aria-busy")')
        screen(p,'evidence')
def run(lab=None,task='entry',log='functional'):
    t=perf_counter();a=Launch()
    f=Path(lab or ROOT/'lab/index.html')
    OUT.mkdir(exist_ok=True,parents=True)
    try:
        doc=dict(version=a.browser.version,entry=sha(f),local_files=True,network=False)
        if task=='entry':
            p=a.tab();visit(p,'reach',lab=f);d=[]
            doc.update(trials=probes(p,d))
            print(len(doc['trials']),'reaches',flush=True)
            cases=earth(p,d)
            print(len(cases),'worlds',flush=True)
            doc['worlds']=len(cases)
            doc['ancestries']=tree(p,d,cases)
            print(doc['ancestries'],'ancestries',flush=True)
            doc.update(learning(p,d,cases))
            doc['estimates']=proofs(p,d)
            print(doc['estimates'],'paired estimates',flush=True)
            doc.update(downloads=d)
            test_rapid(p)
            p.close()
            if (f.parent/'Chinese.html').exists():
                for entry in ('Chinese','Software'):
                    q=a.tab(1350,840)
                    q.goto((f.parent/(entry+'.html')).resolve().as_uri())
                    screen(q,'reach')
                    if entry=='Chinese':assert q.get_attribute('html','lang').startswith('zh')
                    if entry=='Software':assert not ev(q,'APEX.current.stage.device')
                    q.close()
                doc['shortcuts']=['Chinese','Software']
        elif task=='viewport':
            doc.update(viewport_run(a,f))
        elif task=='software':
            doc.update(viewport_run(a,f,True,[(390,844),(1280,800)]))
        else:raise ValueError(task)
        local=[v for v in a.resources if v.startswith('file:')]
        other=[v for v in a.resources if not v.startswith(('file:','blob:','data:','about:'))]
        assert not other,other
        if (f.parent/'Chinese.html').exists():
            for url in local:
                path=unquote(urlparse(url).path)
                assert Path(path[1:] if os.name=='nt' else path).resolve().is_relative_to(f.resolve().parent),path
        doc.update(seconds=perf_counter()-t,alerts=a.alarms,requests_failed=[q[1] for q in a.requests],files_opened=len(local),external_requests=len(other))
        put(OUT/(log+'.json'),doc)
        print(task,'seconds',doc['seconds'],'flags',doc.get('flagged',0),'alarms',a.alarms,'missing',a.requests[:2])
        assert not a.alarms and not a.requests
        assert doc.get('flagged',0)==0
    finally:a.close()
if __name__=='__main__':run(*sys.argv[1:])
