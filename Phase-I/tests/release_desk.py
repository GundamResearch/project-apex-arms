"""Exercise all personal draft buttons with an in-page clipboard double. No OS clipboard writes."""
from press_accept import *
def run():
    root=ROOT/'发布'
    errors=[];links=0;external=0
    with browser(1480,940)as p:
        p.add_init_script("""Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{window.localCopyCheck=text}}}); document.execCommand=()=>false;""")
        p.on('request',lambda r:errors.append(r.url)if r.url.startswith(('http:','https:'))else None)
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('requestfailed',lambda req:errors.append(req.url))
        p.goto((root/'发布工作台.html').as_uri())
        p.set_default_timeout(5500)
        p.evaluate('document.fonts.ready')
        assert p.evaluate('[...document.images].every(i=>i.complete && i.naturalWidth>0)')
        for href in p.eval_on_selector_all('a[href]','els=>els.map(x=>x.href)'):
            u=urlparse(href)
            if u.scheme=='https':
                external+=1;continue
            dest=Path(url2pathname(u.path)).resolve()
            assert u.scheme=='file' and dest.is_relative_to(ROOT) and dest.is_file(),href
            if u.fragment:assert ('id="'+unquote(u.fragment)+'"')in dest.read_text('utf8'),href
            links+=1
        shotpx(p,'publicationDesk')
        p.locator('summary').first.click()
        draft=p.locator('article')
        copy=[]
        for j in range(draft.count()):
            card=draft.nth(j)
            name=card.locator('h3').text_content();body=card.locator('.eng').text_content()
            value,limit=[int(k.strip())for k in card.locator('header span').text_content().split('/')]
            assert value==len(body)<=limit
            if limit==280:
                norm=re.sub('https?://\\S+','x'*23,body)
                weighted=sum(1 if ord(c)<4352 or 8192<=ord(c)<=8205 else 2 for c in norm)
                assert weighted<=280,(weighted,name)
            p.evaluate("window.localCopyCheck=null")
            card.locator('button').click()
            p.wait_for_function('window.localCopyCheck!==null')
            assert p.evaluate('window.localCopyCheck')==body
            copy.append(name+'\n'+body)
        assert '\n\n'.join(copy).strip()==(root/'English-copy.txt').read_text('utf-8-sig').strip()
        assert copy[0].split('\n',1)[1].strip()==(ROOT/'media/X_draft.txt').read_text('utf-8-sig').strip()
        for w in [320,360,390,600,725,1024,1490]:sized(p,w)
        assert not errors,errors
    report=dict(fields=len(copy),local=links,remote_anchors=external,clipboard_double=True,errors=errors,sha=digest((root/'发布工作台.html').read_bytes()))
    writej(LOG/'desk-test.json',report);print(report)
if __name__=='__main__':run()
