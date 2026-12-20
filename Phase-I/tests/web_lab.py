"""Test the actual, unserved file:// lab on Windows Edge in an isolated, offline context."""
import sys,os,io,csv,json,contextlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import ROOT,W,writej,LOG
from playwright.sync_api import sync_playwright
LOG=Path(os.environ.get('APEX_TEST_LOG',LOG))
LOG.mkdir(parents=True,exist_ok=True)
QA=W/'qa'
QA.mkdir(exist_ok=True,parents=True)
EDGE=Path(os.environ.get('APEX_BROWSER',r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'))
@contextlib.contextmanager
def browser(width=1480,height=938,dpr=1):
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=EDGE,headless=True,downloads_path=QA,args=['--disable-background-networking','--disable-sync','--no-first-run','--disable-component-update'])
        c=b.new_context(viewport={'width':width,'height':height},device_scale_factor=dpr,offline=True,accept_downloads=True,locale='zh-CN')
        page=c.new_page()
        page.set_default_timeout(24000)
        try:yield page
        finally:c.close();b.close()
def shot(page,name,whole=False):
    page.wait_for_timeout(220)
    page.screenshot(path=QA/(name+'.png'),full_page=whole,animations='disabled')
def load(page):
    errors=[];web=[]
    def failed(req):
        if req.url.startswith('file:') and 'ERR_ABORTED' not in str(req.failure):
            errors.append('local resource '+req.url+' '+str(req.failure))
    page.on('requestfailed',failed)
    page.on('response',lambda res:errors.append('local response '+res.url)if res.url.startswith('file:') and res.status>=400 else None)
    page.on('pageerror',lambda e:(errors.append(str(e)),print('ERR',e)))
    page.on('console',lambda msg:print(msg.type,msg.text[:200]) if msg.type in ('error','warning') else None)
    page.on('request',lambda r:web.append(r.url) if r.url.startswith(('http:','https:')) else None)
    page.goto((Path(os.environ.get('APEX_WEB_ROOT',ROOT/'lab'))/'index.html').as_uri())
    page.wait_for_function("()=>typeof S!=='undefined' && (S.initialized || !$('fault').hidden)",timeout=30000)
    assert page.locator('#fault').is_hidden(),page.locator('#faultText').inner_text()
    page.wait_for_function("()=>$('busy').hidden")
    return errors,web
def check():
    t=time.perf_counter()
    a={}
    with browser() as page:
        errors,web=load(page)
        js=page.evaluate
        def ready():
            page.wait_for_function("()=>$('busy').hidden && S.rec===anim(S.id).clips[S.test] && S.view.last===S.id")
        def csvdownload(btn,n):
            with page.expect_download() as dl:page.locator(btn).click()
            d=dl.value
            with d.path().open(encoding='utf-8-sig',newline='') as file:rows=list(csv.reader(file))
            d.delete()
            assert len(rows)==n+1 and all(len(row)==len(rows[0]) for row in rows),(btn,n,len(rows))
            print(btn,'csv',n,len(rows[0]))
            return len(rows)-1
        a['renderer']=js("""()=>{
        const gl=S.view.renderer.getContext(),raw=gl.getExtension('WEBGL_debug_renderer_info');
        return {vendor:raw?gl.getParameter(raw.UNMASKED_RENDERER_WEBGL):'masked',triangles:S.view.renderer.info.render.triangles,bodies:S.view.objects.length,flat:S.view.flat}}""")
        assert not a['renderer']['flat'] and a['renderer']['bodies']==21 and a['renderer']['triangles']>390000
        shot(page,'gait')
        page.click('#help');assert page.locator('dialog').is_visible();page.keyboard.press('Escape')
        assert not page.locator('dialog').is_visible()
        base=js('S.time')
        page.click('#play');page.wait_for_function('()=>S.time>'+str(base+.10));page.click('#play')
        assert not js('S.play')
        page.click('#back');before=js('S.time');page.click('#forward');assert abs(js('S.time')-before-.005)<1e-8
        page.locator('#scrub').focus();page.keyboard.press('Home');assert js('S.time')==0
        page.keyboard.press('End');assert js('S.time')>=10.
        page.click('#peakBtn');assert abs(js('S.time-S.rec.p.peakt[2]'))<1e-9
        a['downloads']={'gait':csvdownload('#exportGait',js('S.clip.t.length'))}
        page.click('[data-view="oblique"]')
        ell=page.locator('#fossil')
        bb=ell.bounding_box()
        ox,oy=bb['x']+255,bb['y']+224
        az=js('S.view.az');page.mouse.move(ox,oy);page.mouse.down();page.mouse.move(ox+84,oy+50,steps=6);page.mouse.up()
        assert abs(js('S.view.az')-az)>.2
        page.mouse.wheel(0,-300);page.wait_for_function('()=>S.view.mag<1')
        page.click('[data-view="side"]')
        js('go(.78)')
        points=js("""()=>S.view.collars.map(k=>{const p=k.position.clone().project(S.view.cam);return [(p.x+1)*S.view.host.clientWidth/2,(1-p.y)*S.view.host.clientHeight/2]})""")
        for j in (0,1,3,4,5):
            page.mouse.click(points[j][0]+bb['x'],points[j][1]+bb['y'])
            if js("S.selected")!=2:break
        assert js('S.selected')!=2
        a['picked_shaft']=js('S.selected')
        for name in ['over','head','leg','oblique']:
            page.click('[data-view="'+name+'"]')
            if name in ['head','leg']:shot(page,name)
        for key in ['forceOn','stressOn','comOn']:
            page.locator('#'+key).uncheck();page.locator('#'+key).check()
        page.click('#axes [data-key="l"]')
        assert js("S.mode==='l'")
        records=[]
        for id,tt in js('Object.entries(cfg.animals).map(([k,v])=>[k,Object.keys(v.clips)])'):
            page.select_option('#animal',id);ready()
            for test in tt:
                page.select_option('#motion',test);ready()
                rec=js("""()=>{go(.713*S.rec.l.time_s);const v=S.view;
                return [S.id,S.test,S.clip.t.length,S.rec.frames,v.last,v.objects.every(b=>b.position.toArray().every(Number.isFinite)&&Math.abs(b.quaternion.length()-1)<1.e-6),S.rec.p.peak_MPa,S.rec.l.peak_MPa]}""")
                assert rec[0]==id and rec[1]==test and rec[2]==rec[3] and rec[4]==id and rec[5],rec
                records.append(rec)
        a['clips']=len(records);assert len(records)==36
        a['frames']=sum(row[2] for row in records)
        assert page.locator('#testTable tbody tr').count()==18
        page.click('[data-tab="evidence"]');shot(page,'evidence',True)
        a['cells']=page.locator('#testTable tbody td').count()
        assert a['cells']==108 and page.locator('#testTable button').count()==30
        a['downloads']['evidence']=csvdownload('#evidenceCsv',108)
        a['matrices']={}
        def source_rows(s):
            with (ROOT/'results'/s).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
        matches=source_rows('disk_contact/summary.csv')
        for kind,n in [('challenge',108),('control',174),('neutral',48),('filter',54),('sizes',102)]:
            page.select_option('#study',kind)
            for option in {'sizes':['common','pulse','ground','both'],'filter':['box']}.get(kind,['box','disk']):
                if kind=='sizes':page.select_option('#policy',option)
                elif kind!='filter':page.click('#groundTabs [data-key="'+option+'"]')
                cell='#testTable tbody td'
                info=js("Array.from(document.querySelectorAll('#testTable thead th')).slice(1).map(e=>e.textContent.trim().split(/\\s+/))")
                assert page.locator(cell).count()==n and page.locator(cell+' > *').count()==n,(kind,option,n,info)
                count=page.locator(cell+' .goodCell').count()
                a['matrices'][kind+'_'+option]=[n,count]
                if kind not in ['sizes','filter']:
                    lookup={x['animal']:str(x[option+'_pass'])+'/'+x['n_pairs'] for x in matches if x['arm']==kind}
                    assert dict(info)==lookup,(kind,option,info,lookup)
                if kind=='challenge' and option=='disk':
                    assert page.locator('#testTable button').count()==6
                    shot(page,'disk',True)
                    page.locator('#testTable button').first.click();ready()
                    assert js("S.id==='Stan'&&S.test==='disk'")
                    shot(page,'disk_gait')
                    page.click('[data-tab="evidence"]')
                if option=='both':a['downloads']['sizes']=csvdownload('#evidenceCsv',n)
        page.select_option('#study','challenge');page.click('#groundTabs [data-key="box"]')
        page.click('[data-tab="jaw"]')
        shot(page,'jaw',True)
        targets=[r for r in source_rows('jaw_audit/tasks.csv') if not float(r['closing_mps'])]
        vals=page.evaluate("x=>x.map(r=>Jaw.calc(r.id,r.task,r.mode,+r.gap_m,.08).value)",targets)
        a['jaw_max_abs_N']=max(abs(u-float(r['capped_N'])) for u,r in zip(vals,targets))
        a['jaw_n']=len(targets)
        assert a['jaw_n']==108 and a['jaw_max_abs_N']<.00001,(a['jaw_n'],a['jaw_max_abs_N'])
        assert abs(float(page.inner_text('#jVal'))-21.86)<.01
        page.select_option('#jAnimal','C1');page.select_option('#jTask','hip475');page.select_option('#jMode','affine')
        page.locator('#jGap').press('End');page.locator('#jShare').press('End')
        assert page.input_value('#jReaction')=='225'
        for name in ['#jtop','#jside','#jdiag']:page.click(name)
        shot(page,'jaw_alt',True)
        a['downloads']['jaw']=csvdownload('#jCsv',432)
        page.click('#jReset');page.select_option('#jAnimal','C2')
        assert page.input_value('#jShare')=='80' and page.input_value('#jGap')=='26'
        page.click('[data-tab="evidence"]')
        page.locator('#testTable button').first.click();ready();assert js("S.id==='Stan'&&S.test==='nominal'")
        page.click('[data-i="2"]');page.click('#axes [data-key="p"]');js('go(.78)');page.click('#openLab')
        page.wait_for_function("()=>$('secTitle').textContent.includes('Stan')")
        shot(page,'lab',True)
        # Check all delivered extrema against the original solver summary rather than a screenshot.
        peaks=js("""async()=>{const out=[];for(const id of Object.keys(cfg.animals))for(const m of ['p','l'])for(let j=0;j<6;j++){
            await Sect.open(id,m,j,.78);const v=Sect.peak([1,1,1]);out.push([id,j,m,v,anim(id).clips.nominal[m].MPa[j]])}return out}""")
        a['section_max_abs_MPa']=max(abs(v-e) for _,_,_,v,e in peaks);a['sections']=len(peaks)
        assert len(peaks)==72 and a['section_max_abs_MPa']<2e-5,a['section_max_abs_MPa']
        page.select_option('#secAnimal','Stan')
        page.wait_for_function("()=>$('secTitle').textContent.includes('Stan')")
        page.select_option('#secBone','2');page.click('#secAxes [data-key="p"]')
        orig=float(page.inner_text('#secPeak'));assert abs(orig-105.957)<.01
        page.click('#findSec');a['section_best']=float(page.inner_text('#secPeak'));assert a['section_best']<orig
        js("""()=>{for(const [k,v] of [['aspect',100],['area',115]]){$(k).value=v;$(k).dispatchEvent(new Event('input'))}}""")
        assert float(page.inner_text('#secPeak'))<orig
        a['downloads']['section']=csvdownload('#secCSV',2001)
        page.click('#resetSec');assert float(page.inner_text('#secPeak'))==orig
        page.click('#backToGait');ready()
        page.click('[data-tab="pool"]');page.wait_for_function("()=>$('npoints').textContent.includes('49,136')")
        shot(page,'pool',True)
        counts={}
        for arm in ['all','F','O']:
            page.select_option('#arm',arm)
            for fil in ['valid','front','strict','retained','contact']:
                page.select_option('#filter',fil)
                counts[arm+'_'+fil]=int(page.inner_text('#npoints').replace(',','').split()[0])
        a['pool']=counts
        assert [counts[k] for k in ['all_strict','all_retained','F_contact','O_contact']]==[2605,980,10,137],counts
        page.select_option('#arm','F')
        page.select_option('#xAxis','1');page.select_option('#yAxis','6')
        page.locator('#scatter').click(position={'x':375,'y':279})
        page.locator('#scatter').press('ArrowRight')
        a['downloads']['filtered']=csvdownload('#poolCsv',10)
        page.fill('#idSearch','FE2-0931189');page.locator('#idSearch').press('Enter')
        assert page.inner_text('#specimenId')=='FE2-0931189'
        page.click('#poolTabs [data-key="params"]');assert page.locator('#metrics dt').count()==30
        a['downloads']['candidate']=csvdownload('#specimenCsv',1)
        page.click('#poolTabs [data-key="values"]');page.click('[data-tab="gait"]');ready()
        a['layout']={}
        for w,h in [(1920,1080),(1366,768),(1024,768),(768,1024),(390,844),(360,800),(320,680)]:
            page.set_viewport_size({'width':w,'height':h})
            for tab in ['gait','lab','jaw','routes','pool','evidence']:
                page.click('[data-tab="'+tab+'"]');page.wait_for_timeout(80)
                a['layout'][f'{w}_{tab}']=js("[innerWidth,document.documentElement.scrollWidth,document.documentElement.scrollHeight]")
                if w==390 or w==1366 and tab=='gait':shot(page,f'{tab}_{w}',True)
        a['overflows']=[k for k,(x,y,z) in a['layout'].items() if y>x+1]
        a['errors']=errors;a['outbound']=web
        a['time_s']=time.perf_counter()-t
        a['browser']=page.context.browser.version
        writej(LOG/'offline_lab_test.json',a)
        print('checked',a)
        assert not (errors or web or a['overflows']),[errors,web,a['overflows']]
if __name__=='__main__':check()