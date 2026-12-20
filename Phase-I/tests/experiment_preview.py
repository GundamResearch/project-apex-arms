from web_lab import browser
from common import *
DEST=W/'edition12/qa';DEST.mkdir(exist_ok=True,parents=True)
with browser(1440,950)as p:
    err=[];p.on('pageerror',lambda e:err.append(str(e)))
    p.set_default_timeout(70000)
    p.goto((ROOT/'publication/index.html').as_uri(),wait_until='load')
    p.add_style_tag(content='html{scroll-behavior:auto!important}')
    assert not err,err
    for w,h,key in [(1440,950,'des'),(390,844,'mob'),(320,720,'narrow')]:
        p.set_viewport_size(dict(width=w,height=h))
        p.locator('#settings button[data-key="U"]').click()
        assert p.locator('#expectCount').inner_text().startswith('98')
        p.locator('.balancepanel').screenshot(path=DEST/f'{key}_dose.png',animations='disabled')
        p.locator('#threshold [data-key="2"]').click()
        if not p.locator('#stressAudit').evaluate('x=>x.open'):p.locator('#stressAudit summary').click()
        assert p.locator('#safeCount').inner_text().startswith('98')
        p.locator('#stressAudit').screenshot(path=DEST/f'{key}_audit.png',animations='disabled')
        print(key,p.evaluate('()=>[innerWidth,document.body.scrollWidth]'),err,flush=True)
    assert not err,err
