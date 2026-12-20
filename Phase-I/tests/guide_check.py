"""Smoke the offline navigation, local links, embedded media, responsive layout and WebGL start."""
from web_lab import *
from urllib.parse import urlparse,unquote
from urllib.request import url2pathname
def run(preview=False):
    directory=W if preview else ROOT
    urls=[];issues=[];broken=[];reports=[]
    with browser(1460,990)as p:
        if preview:p.route('**/media/**',lambda r:r.fulfill(path=ROOT/'media'/r.request.url.split('/')[-1]))
        def net(req):
            if req.url.startswith(('http:','https:')):urls.append(req.url)
        p.on('request',net)
        p.on('pageerror',lambda e:issues.append(str(e)))
        p.on('requestfailed',lambda r:broken.append((r.url,r.failure)) if 'ERR_ABORTED' not in str(r.failure)else None)
        p.goto((directory/'验收说明.html').as_uri())
        p.evaluate('document.fonts.ready')
        assert p.locator('h1').count()==1
        allinks=p.evaluate("()=>[...document.querySelectorAll('a')].map(x=>[x.href,x.textContent])")
        if not preview:
            for a,label in allinks:
                p0=urlparse(a)
                assert p0.scheme=='file'and Path(url2pathname(p0.path)).exists(),(a,label)
            assert p.evaluate("()=>[...document.images].every(x=>x.naturalWidth>0)")
        for w in [1540,1280,1024,760,570,390,360,320]:
            p.set_viewport_size({'width':w,'height':990})
            r=p.evaluate("()=>[innerWidth,document.body.scrollWidth,document.documentElement.scrollHeight]")
            assert r[0]==r[1],r
            reports.append(r)
            if w in (1540,390):shot(p,'guide_'+str(w))
        if not preview:
            p.set_viewport_size({'width':1440,'height':980})
            p.locator('video').scroll_into_view_if_needed()
            p.evaluate("()=>{const v=document.querySelector('video');v.muted=true;return v.play()}")
            p.wait_for_function("()=>document.querySelector('video').currentTime>.1")
            duration=p.evaluate("()=>{const v=document.querySelector('video');v.pause();return [v.duration,v.videoWidth,v.videoHeight]}")
            assert duration==[40,1080,1920],duration
            p.locator('nav a[href="publication/index.html"]').first.click()
            p.locator('nav a[href="#scale"]').click()
            p.wait_for_selector('#widthRows button[data-width="0.625"]')
            counts=[int(p.locator('#lowerCount').inner_text())]
            for s in ('0.625','1.25'):
                p.locator('#widthRows button[data-width="'+s+'"]').click()
                counts.append(int(p.locator('#lowerCount').inner_text()))
            assert counts==[0,24,64],counts
            p.select_option('#scaleBuild','L')
            assert int(p.locator('#lowerCount').inner_text())==0
            p.goto((directory/'验收说明.html').as_uri())
            p.locator('nav a[href="lab/index.html"]').first.click()
            p.wait_for_function("()=>typeof S!=='undefined' && S.initialized&& !$('busy').hidden===false")
            assert p.locator('#fault').is_hidden()and p.evaluate("()=>!S.view.flat&&S.view.objects.length===21")
            shot(p,'acceptance_gait')
            rec=dict(local_links=len(allinks),layout=reports,duration=duration,scale_B=counts,control_L=0,errors=issues,missing=broken,requests=urls)
            assert not issues and not broken and not urls,rec
            writej(LOG/'guide_test.json',rec);print(rec)
        else:print(reports,issues,broken,urls)
if __name__=='__main__':run('--preview'in sys.argv)
