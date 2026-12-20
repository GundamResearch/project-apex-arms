"""Offline screen proofs of the public edition on desktop and narrow phone widths."""
from web_lab import browser
from common import *
import argparse
DEST=W/'edition12/qa';DEST.mkdir(exist_ok=True,parents=True)
def run(w,h,name,section=None):
    with browser(w,h)as p:
        errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('requestfailed',lambda r:errors.append(r.url.split('/')[-1]+' '+str(r.failure)))
        p.goto((ROOT/'publication/index.html').as_uri(),wait_until='load')
        p.add_style_tag(content='html{scroll-behavior:auto!important}')
        def take(tag):p.screenshot(path=DEST/(name+'_'+tag+'.png'),animations='disabled')
        def go(sel):p.locator(sel).first.evaluate("a=>a.scrollIntoView({block:'start',behavior:'instant'})")
        take('start')
        go('#lab')
        p.wait_for_function("()=>!document.getElementById('play').disabled||document.getElementById('webglError').textContent.length>0",timeout=70000)
        p.wait_for_timeout(200)
        take('lab')
        if section!='short':
            go('.readouts');take('meters');go('#anatomy');take('plates')
            go('#findings');take('scatter')
            go('.closing');take('finish')
        print(w,errors,p.evaluate("""()=>[document.documentElement.scrollWidth,document.body.scrollWidth,document.getElementById('webglError').textContent]"""),flush=True)
        assert not errors,errors
if __name__=='__main__':
    for w,h,name in [(1480,966,'desk'),(390,844,'phone')]:
        run(w,h,name,'short'if '--short'in sys.argv else None)
