"""Proof the newsroom with no network access."""
from web_lab import browser
from common import *
dest=W/'edition12/qa'
with browser(1440,960)as p:
    p.set_default_timeout(75000)
    err=[];p.on('pageerror',lambda e:err.append(str(e)))
    p.on('requestfailed',lambda r:err.append(r.url))
    for tag,url in [('paper','publication/press.html'),('gallery','publication/figures/index.html'),('evidence','publication/check.html'),('drafts','发布/发布工作台.html')]:
        p.goto((ROOT/url).as_uri(),wait_until='load')
        for kind,w,h in [('desk',1440,958),('mob',390,844),('narrow',320,760)]:
            p.set_viewport_size(dict(width=w,height=h))
            p.evaluate("()=>{scrollTo(0,0);document.querySelectorAll('details').forEach(x=>x.open=true)}")
            if kind!='narrow':p.screenshot(path=dest/(tag+'_'+kind+'.png'),animations='disabled')
            faults=p.evaluate("""()=>Array.from(document.querySelectorAll("p,a,button,li,pre,span,h1,h2,h3,summary,b")).filter(x=>x.offsetWidth>0&&(x.getBoundingClientRect().right>innerWidth+1||x.getBoundingClientRect().left<-.5)).map(x=>x.innerText.slice(0,40))""")
            print(tag,w,p.evaluate('()=>[innerWidth,document.body.scrollWidth]'),faults,flush=True)
    print(err);assert not err
