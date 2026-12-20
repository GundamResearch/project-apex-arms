"""Check a normal file:// launch offline, including dynamic links, film and CSV output."""
from io_apex import *
from lab_preview import Launch,ART
from urllib.parse import urlparse,unquote,urljoin
import io,time,os,sys,math,re
from pathlib import Path
import pymupdf
Q=OUT/'release/qa'
WK=Path(os.environ['APEX_WORK'])/'tmp'
LOCAL=Path(os.environ['APEX_LIB'])
STORY='启动 PROJECT APEX.html'
def address(u):
    part=urlparse(u);s=unquote(part.path)
    return Path(s[1:] if s.startswith('/') and os.name=='nt' else s).resolve()
def test(home,key,fast=False):
    master=home.resolve()==ROOT.resolve()
    start=time.perf_counter();hub=Launch()
    visited=[];urls=set();bounds=[];pics=[];errors=[];plays=[];portrait=0;rows=[]
    roots=[home,LOCAL] if master else [home]
    def check(u,who):
        urls.add(u)
        loc=urlparse(u)
        if loc.scheme=='file':
            f=address(u)
            if not any(f.is_relative_to(a) for a in roots):errors.append(('outside',str(f),who))
            elif not f.is_file():errors.append(('missing',str(f),who))
            elif f.suffix=='.pdf' and loc.fragment.startswith('page='):
                with pymupdf.open(f) as d:
                    if not(1<=int(loc.fragment[5:])<=len(d)):errors.append(('page',str(f),who))
    def inspect(p,name,page,sec=''):
        p.goto(page.as_uri()+('#'+sec if sec else ''),wait_until='load',timeout=26000)
        if sec:
            p.wait_for_function("v=>document.body.dataset.ready===v",arg=sec.split('/')[0],timeout=9000)
        if sec and sec.startswith(('profiles/','directions/')):
            p.wait_for_selector('#ghost',timeout=7500)
        data=p.evaluate("""async()=>{
          const ims=Array.from(document.images);
          for(const img of ims)img.loading='eager';
          await Promise.all(ims.map(i=>i.decode().catch(()=>null)));
          return [document.documentElement.scrollWidth-innerWidth,ims.filter(i=>i.naturalWidth===0).map(i=>i.src),
            Array.from(document.querySelectorAll('a[href],link[href],script[src],img[src],video[src]')).map(x=>x.href||x.src).filter(x=>typeof x==='string'),
            document.title,innerWidth,document.documentElement.lang];
        }""")
        if data[0]>1:bounds.append((name,data[0],data[-2]))
        if data[1]:errors.append(('images',data[1],name))
        if not data[3] or not data[5]:errors.append(('meta',name))
        for u in data[2]:check(u,name)
        visited.append((name,data[-2],len(data[2])))
    def play(p,name):
        v=p.locator('video')
        assert v.count()==1,name
        p.wait_for_function("document.querySelector('video').readyState>=1",timeout=9000)
        p.bring_to_front()
        v.scroll_into_view_if_needed()
        result=p.evaluate("""async()=>{
          const v=document.querySelector('video');v.muted=true;
          await v.play();const start=performance.now();
          while(v.currentTime<0.2 && performance.now()-start<7000) await new Promise(r=>setTimeout(r,80));
          v.pause();
          return [v.videoWidth,v.videoHeight,v.duration,v.currentTime,v.error?.code||0]
        }""")
        assert result[:3]==[1920,1080,52] and result[3]>0 and not result[4],result
        for lang in ('zh','en'):
            p.locator('.filmbar select').select_option(lang)
            spans=p.evaluate('(l)=>APEX_CAPTIONS[l]',lang)
            assert len(spans)==13
            for lo,hi,expected in spans:
                s=p.evaluate("""async t=>{
                    const v=document.querySelector('video');
                    await new Promise((resolve,reject)=>{
                      const timer=setTimeout(()=>reject(Error('video seek')),5000);
                      v.addEventListener('seeked',()=>{clearTimeout(timer);resolve()},{once:true});v.currentTime=t
                    });
                    return [document.querySelector('.filmcue').textContent,v.readyState,v.error?.code||0];
                }""",(lo+hi)/2.)
                assert s[0]==expected and s[2]==0,(name,s,lo,expected)
        p.locator('.filmbar select').select_option('off')
        assert p.locator('.filmcue').is_hidden()
        plays.append(dict(route=name,stream=result,cues=26))
    try:
        for width,height in ([(1390,880)] if fast else [(1390,880),(390,845)]):
            p=hub.tab(width,height);p.set_default_timeout(8500)
            for name in ['index.html',STORY]:
                paths=['home','directions/332','directions/672','directions/1012','profiles/61','profiles/0','profiles/73','profiles/50','profiles/48','choose','labs','papers','papers/kits','media']
                if width<600:paths=[s for s in paths if s not in ['directions/672','directions/1012','profiles/0','profiles/50','profiles/73','papers/kits']]
                for path in paths:
                    tag=name+'#'+path
                    inspect(p,tag,home/name,path)
                    if path.startswith(('profiles/','directions/')):
                        assert p.locator('.port canvas').count()==1,tag
                        assert p.locator('.port canvas').first.evaluate("(x)=>x.width>0&&x.height>0"),tag
                        for k in ('#ghost','#closeup'):
                            p.locator(k).click()
                            assert p.get_attribute(k,'aria-pressed')=='true'
                        p.locator('#right').click()
                        p.locator('#reset').click()
                        assert p.get_attribute('#closeup','aria-pressed')=='false'
                        portrait+=1
                        if path.startswith('profiles/'):
                            assert p.locator('#run option').count()==128
                            p.select_option('#run','48')
                            assert p.locator('#graph svg').count()>0
                        else:
                            assert p.locator('#levels tbody tr').count()>=5
                    if path=='choose':
                        assert p.locator('#cells button').count()==246
                        p.locator('#plus').click()
                        p.locator('#bit').click()
                        ok=p.locator('.readout').get_attribute('class')
                        p.locator('#blind').click()
                        no=p.locator('.readout').get_attribute('class')
                        assert ' no' not in ok and ' no' in no,(ok,no)
                        with p.expect_download() as d:p.locator('#export').click()
                        item=d.value
                        assert item.failure() is None
                        contents=list(csv.DictReader(io.StringIO(item.path().read_text(encoding='utf8'))))
                        assert len(contents)==246
                        assert [int(v['pass']) for v in contents]==p.locator('#cells button').evaluate_all('(buttons)=>buttons.map(k=>+k.dataset.pass)')
                        rows.append(len(contents))
                    if path=='media' and width>=1000:play(p,tag)
                    if path=='home':
                        a=p.locator('html').get_attribute('lang')
                        p.locator('#lang').click()
                        assert p.locator('html').get_attribute('lang')!=a
                        p.locator('#lang').click()
                print('read',width,name,len(visited),'warnings',errors[:2],bounds[:2],flush=True)
            for f in sorted((home/'guide').glob('*.html'))+([*home.glob('给*.html'),home/'验收说明.html'] if master else []):
                if not f.exists():continue
                inspect(p,f.name,f)
                if f.stem=='social':
                    assert p.locator('.copy').count()>=9
                    if width>=1000:play(p,f.name)
            p.close()
        bad=[v for v in hub.requests if not (v[0].endswith('.mp4') and v[1]=='net::ERR_ABORTED')]
        stopped=len(hub.requests)-len(bad)
        remote=[s for s in hub.resources if not s.startswith(('file:','blob:','data:','about:'))]
        for u in hub.resources:
            if u.startswith('file:'):check(u,'requested')
        own=lambda a:str(a).replace(home.as_posix(),'[review]').replace(str(home),'[review]')
        report=dict(version=hub.browser.version,master=master,visits=visited,checked_destinations=len(urls),
             unique_local_requests=len([u for u in hub.resources if u.startswith('file:')]),runs_3d=portrait,exports=rows,
             films=plays,network=remote,page_errors=hub.alarms,request_errors=bad,cancelled_video_requests=stopped,
             layout=bounds,missing=[own(x) for x in errors],seconds=time.perf_counter()-start)
        put(Q/('portal_'+key+'.json'),report)
        print('portal',len(visited),len(urls),len(remote),len(plays),portrait,'errors',errors[:4],hub.alarms[:2],bad[:2],bounds[:5],round(report['seconds'],1))
        assert not (remote or errors or bad or hub.alarms or bounds),report['missing'][:4]
    finally:hub.close()
if __name__=='__main__':
    name=sys.argv[1]
    d=ROOT if name=='local' else WK/('移动验收 '+name)/'APEX Review'
    test(d,name,'fast' in sys.argv)
