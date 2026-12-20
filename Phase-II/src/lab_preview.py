"""Headless, offline QA. No contact with external pages. Temporary profile under APEX_WORK."""
import os,sys,json
from pathlib import Path
from io_apex import ROOT
from playwright.sync_api import sync_playwright
ART=Path(os.environ.get('APEX_WORK',ROOT/'results/build'))/'tmp/lab'
ART.mkdir(exist_ok=True,parents=True)
class Launch:
    def __init__(self):
        self.p=sync_playwright().start()
        loc=os.environ.get('APEX_BROWSER',r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
        args=['--disable-background-networking','--disable-sync','--no-first-run','--disk-cache-dir='+str(ART/'cache')]
        env={k:v for k,v in os.environ.items() if not k.upper().startswith(('APEX_','PYTHON','CUDA','BLENDER','CUPY'))}
        env['PATH']=os.pathsep.join(str(Path(env['SYSTEMROOT'])/folder) for folder in ('System32','','System32/wbem'))
        self.browser=self.p.chromium.launch(executable_path=loc if Path(loc).is_file() else None,headless=True,args=args,env=env)
        self.requests=[];self.resources=set();self.alarms=[]
        self.hooks=[]
    def tab(self,w=1440,h=900,d=1):
        p=self.browser.new_page(viewport=dict(width=w,height=h),device_scale_factor=d,offline=True)
        p.on('request',lambda r:self.resources.add(r.url))
        p.on('pageerror',lambda e:self.alarms.append(str(e)))
        p.on('console',lambda e:print(e.type,e.text[:400],flush=True) if e.type=='error' else self.hooks.append(e.text))
        p.on('requestfailed',lambda r:self.requests.append((r.url,r.failure)))
        return p
    def close(self):
        self.browser.close();self.p.stop()
def visit(page,key='reach',query='',lab=None):
    f=Path(lab or ROOT/'lab/index.html')
    page.goto(f.resolve().as_uri()+'?'+query+'#'+key,wait_until='load',timeout=30000)
    try:page.wait_for_selector('body[data-loaded="'+key+'"]',timeout=8000)
    except Exception:
        print('status',page.locator('#status').inner_text())
        raise
    page.evaluate('()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))')
def snap(p,name,full=False):
    p.screenshot(path=ART/(name+'.png'),full_page=full)
    print(name,p.evaluate('''()=>({width:document.documentElement.scrollWidth,inner:innerWidth,h:document.body.offsetHeight,
        webgl:!!APEX.current?.stage?.device, frame:APEX.current?.clock?.frame,
        tip:APEX.current?.rig?.verify?.(), stage:document.querySelector('.space')?.getBoundingClientRect().height})'''),flush=True)
def preview(key,size,query='',suffix='',steps=()):
    w,h=map(int,size.split('x'))
    a=Launch()
    try:
        p=a.tab(w,h);visit(p,key,query)
        tag=key+'_'+size+suffix
        snap(p,tag,True)
        for j,script in enumerate(steps):
            p.evaluate(script);p.wait_for_timeout(320);snap(p,tag+'_'+str(j))
    finally:
        print('client',a.alarms,a.requests[:10],a.hooks[:2]);a.close()
if __name__=='__main__':preview(*sys.argv[1:])
