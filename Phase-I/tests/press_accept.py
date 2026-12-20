"""Cold-boot the ordinary offline handoff in a fresh Edge profile. No UI fixtures."""
from web_lab import *
import hashlib, gzip, re, random, math
from urllib.parse import unquote,urlparse
from urllib.request import url2pathname
PUB=Path(os.getenv('APEX_PUBLIC_TEST',ROOT/'publication'))
PROOF='--proof'in sys.argv
CACHE=W/'edition12/qa'
CACHE.mkdir(parents=True,exist_ok=True)
def data(k):return json.loads((PUB/'data'/(k+'.json')).read_text('utf8'))
def digest(blob):return hashlib.sha256(blob).hexdigest()
def evidence():
    if PROOF:return
    manifest=(PUB/'SHA256SUMS').read_text('utf8').splitlines()
    found={}
    for row in manifest:
        h,n=row.split('  ',1)
        assert (PUB/n).resolve().is_relative_to(PUB.resolve())
        assert n not in found
        found[n]=h
    matches={p.relative_to(PUB).as_posix():digest(p.read_bytes()) for p in PUB.rglob('*')if p.is_file()and p.name!='SHA256SUMS'}
    assert found==matches,(found.keys()^matches.keys())
    return len(matches)
def load(p,rel,errors):
    def bad(r):
        if 'ERR_ABORTED' not in str(r.failure): errors.append([r.url,r.failure])
    p.on('requestfailed',bad)
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('request',lambda r:errors.append(r.url)if r.url.startswith(('http:','https:'))else None)
    p.set_default_timeout(100000)
    p.goto((PUB/rel).as_uri(),wait_until='load',timeout=120000)
    p.add_style_tag(content='*{scroll-behavior:auto!important;transition:none!important}')
    p.evaluate('document.fonts.ready')
def sized(p,w):
    p.set_viewport_size({'width':w,'height':940 if w>900 else 844})
    sx=p.evaluate('()=>[document.documentElement.scrollWidth,document.body.scrollWidth,innerWidth]')
    assert max(sx)<=w,(w,sx)
def go(p,sel):
    p.locator(sel).first.evaluate("a=>a.scrollIntoView({block:'start',behavior:'instant'})")
def setvalue(p,sel,v):
    p.locator(sel).evaluate("(el,x)=>{el.value=x;el.dispatchEvent(new Event('input',{bubbles:true}))}",v)
def key(p,sel,k):
    p.locator(sel+' button[data-key="'+str(k)+'"]').click()
def label(p,sel):return p.locator(sel).text_content().strip()
def frac(p,sel):return list(map(int,re.findall(r'\d+',label(p,sel))))
def shotpx(p,tag):
    p.screenshot(path=CACHE/(tag+'.png'),animations='disabled')
def xscore(p):
    f=data('F12_N')['paired'];counts=[]
    for s in ('1','5','10','2'):
        key(p,'#threshold',s)
        assert frac(p,'#fraction')==[f[s]['both'],f[s]['n']]
        assert p.locator('#pairedFig circle').count()==2*f[s]['n']
        assert str(128-f[s]['n'])+' of 128' in label(p,'#missing')
        counts.append(frac(p,'#fraction'))
    go(p,'#stressAudit')
    p.click('#stressAudit summary')
    assert p.locator('#auditMethod').is_visible()
    print(p.evaluate("()=>[document.getElementById('safeCount').textContent, document.getElementById('tolerance').outerHTML,window.APEX_TRIALS?.scores['2'][0].length]"),flush=True)
    for k in [0,1,2,5,0]:
        setvalue(p,'#tolerance',k)
        print('Guard',k,label(p,'#tolValue'),label(p,'#safeCount'),label(p,'#safeExplain'),data('Readouts')['2']['worst']['count'][str(k)],flush=True)
        assert frac(p,'#safeCount')==[int(data('Readouts')['2']['worst']['count'][str(k)]),128]
    options=p.locator('#auditMethod option').evaluate_all('ns=>ns.map(x=>x.value)')
    audit=[(o,p.select_option('#auditMethod',o) and frac(p,'#safeCount')[0])for o in options]
    assert 105 in dict(audit).values()and 38 in dict(audit).values(),audit
    p.select_option('#auditMethod',options[0]);setvalue(p,'#tolerance',2)
    assert frac(p,'#safeCount')==[98,128]
    with (PUB/'data/Rules_grid.csv').open(encoding='utf-8-sig')as h:
        grid={int(r['ceiling']):[int(r[v])for v in 'SGAR']for r in csv.DictReader(h)}
    for k in (100,139,152,153,160,210):
        if k in (100,160,210):key(p,'#examples',k)
        else:setvalue(p,'#ceiling',k)
        assert [int(label(p,'#row'+b+' > :last-child'))for b in 'SGAR']==grid[k],(k,label(p,'#ruleBars'),grid[k])
    assert grid[100]==[0,0,0,14]and grid[160]==[82,96,36,45]
    assert p.locator('#race tbody tr').count()==4
    controls=data('Crossover')['comparisons']
    for k in ('inherited','commonR','commonS'):
        key(p,'#pairMode',k);r=controls[k]
        assert frac(p,'#sameScore')==[r['validS'],r['validR']]
        assert frac(p,'#leadCount')==[r['validS']-r['validR'],64]
    go(p,'#pairMode');shotpx(p,'control_desktop')
    return dict(fractions=counts,readouts=audit,slider={k:grid[k]for k in [100,152,153,160]},controls=3)
def forecast(p):
    q=data('Forecast_chart');observed={}
    if not PROOF or (PUB/'data/U14.json').is_file():
        p.click('#testBtn')
        assert p.locator('#observed').is_visible()
        observed=data('U14')['by_build']
    for k in ['G','R','D18','D12','U','D06']:
        key(p,'#settings',k)
        assert frac(p,'#expectCount')==[q[k]['hits'],108]
        assert p.locator('#intervalGrid .hit').count()==q[k]['hits']
        if k=='U':assert '12.22 kg'in label(p,'#shift')
        if k=='D06':assert '8.34 kg'in label(p,'#shift')
        if observed:assert frac(p,'#actualHits')==[observed[k]['both'],64]
    setvalue(p,'#transfer','13.74')
    assert '13.74%'in label(p,'#shift')
    if observed:
        assert label(p,'#actualHits')=='Untested'and p.locator('#doseChart button[aria-pressed=true]').count()==0
        key(p,'#doseChart','U')
        assert '8.79%'in label(p,'#shift') and p.locator('#settings button[data-key=U]').get_attribute('aria-pressed')=='true'
        assert len(label(p,'#comparePrediction'))>130
        go(p,'#observed')
        shotpx(p,'dose_observed')
        p.click('#testBtn')
        assert not p.locator('#observed').is_visible()
    return {'levels':6,'observed':len(observed)}
def decision(p):
    if PROOF and not (PUB/'data/Z14.json').is_file():return None
    import csv
    obj=data('Z14')
    go(p,'#choose')
    assert p.locator('#choose').is_visible()
    def read_rows(table):
        with (PUB/'data'/table).open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
    holdout=read_rows('Z14_cells.csv')
    init=read_rows('M14_cells.csv')+read_rows('U14_cells.csv')
    keys=list(obj['transfer']['worst'])
    limits=[100,109,118,132,145,160]
    count=0
    for v in ['S4','23','104']:
        p.select_option('#driveZ',v)
        n=32 if v=='S4' else 16
        raw=init if v=='S4'else holdout
        for i,lim in enumerate(limits):
            j=[0,100,67,33,50,88][i]
            b=keys[(i+int(v!='S4'))%7]
            p.select_option('#frozen',b)
            setvalue(p,'#limitZ',lim);setvalue(p,'#originZ',j)
            actual={}
            result=p.evaluate("()=>Object.fromEntries(Array.from(document.querySelectorAll('#regretRows .rankrow'),r=>[r.id.slice(6),[r.querySelector('b').innerText,r.classList.contains('chosen'),r.classList.contains('winner')]]))")
            for k in keys:
                wanted=k if v=='S4'else k+'v'+str(int(v)).zfill(3)
                experiment=[q for q in raw if q['arm']=='N' and q['case'][0]in 'PQ'and q['cell']==wanted]
                assert len(experiment)==2*n
                actual[k]=sum((j if q['case'][0]=='Q'else 100-j) for q in experiment if int(q['comparable'])and float(q['peak'])<=lim)/n
            for k,r in result.items():
                assert abs(float(r[0].rstrip('%'))-actual[k])<.05001
                assert r[1]==(b==k) and r[2]==(actual[k]>0 and actual[k]==max(actual.values()))
                count+=1
            assert abs(float(label(p,'#lossZ').split()[0])-max(actual.values())+actual[b])<.05001
    p.select_option('#frozen','D12')
    p.click('#minimaxBtn');assert p.locator('#minimax').is_visible()
    assert '12%'in label(p,'#minimax')
    go(p,'#choose');shotpx(p,'decision_full')
    p.click('#minimaxBtn');assert p.locator('#minimax').is_hidden()
    return dict(scores=count,drives=3)
def replay(p):
    go(p,'#lab')
    p.wait_for_function("()=>!document.getElementById('play').disabled||document.getElementById('webglError').textContent.length>0")
    assert not label(p,'#webglError')
    traces=p.evaluate('()=>window.APEX_MOVEMENT.tracks')
    extra=['M14_'+s+'_'+l for l in ('box','disk')for s in ['S','G','D06','U','D12','D18','R']]
    areas=['L16_'+s+'_'+l for l in ('box','disk')for s in 'SVWL']
    twist=['B17_'+s+'_'+l for l in ('box','disk')for s in 'SLB']
    assert set(traces)==set(extra+areas+twist)|{k+'_'+g for k in 'SGAR' for g in ('box','disk')}|{'free','hinge'}
    web=p.evaluate("""()=>{let gl=document.querySelector('#skeleton').getContext('webgl2'),d=gl.getExtension('WEBGL_debug_renderer_info');return [d?gl.getParameter(d.UNMASKED_RENDERER_WEBGL):'unavailable',window.APEX_MOVEMENT.bodies.length]}""")
    assert web[1]==21
    def canvas():
        return digest(p.locator('#skeleton').screenshot())
    base=canvas()
    for name in ('oblique','hindlimb','lateral'):
        p.click('#'+name)
        assert p.get_attribute('#'+name,'aria-pressed')=='true'
        if name!='lateral':assert base!=canvas()
    p.focus('#skeleton');p.keyboard.press('ArrowLeft');p.keyboard.press('=')
    assert label(p,'#viewTitle')=='Custom view'and canvas()!=base
    p.click('#lateral');b=p.locator('#skeleton').bounding_box()
    x=b['x']+b['width']*.51;y=b['y']+b['height']*.5
    p.mouse.move(x,y);p.mouse.down();p.mouse.move(x+67,y-21,steps=5);p.mouse.up()
    assert label(p,'#viewTitle')=='Custom view'
    p.click('#lateral')
    p.select_option('#rate','.1');setvalue(p,'#frame',0);p.click('#play')
    p.wait_for_function("()=>document.getElementById('frame').valueAsNumber>=5")
    p.click('#play')
    assert p.get_attribute('#play','aria-label')=='Play'
    p.select_option('#rate','1')
    seen=[]
    for k in [s+'_'+l for l in ('box','disk')for s in 'SGAR']+extra+areas+twist+['hinge','free']:
        track=traces[k];release=k in ('hinge','free')
        if release:
            if k=='hinge':key(p,'#mode','release')
            key(p,'#forms',k)
            assert p.locator('#lawField').is_hidden()
        else:
            if k.startswith('B17_'):
                if k==twist[0]:key(p,'#mode','shear')
                _,m,law=k.split('_')
            elif k.startswith('L16_'):
                if k==areas[0]:key(p,'#mode','space')
                _,m,law=k.split('_')
            elif k.startswith('M14_'):
                if k==extra[0]:key(p,'#mode','dose')
                _,m,law=k.split('_')
            else:m,law=k.split('_')
            p.select_option('#law',law);key(p,'#forms',m)
        with p.expect_download() as transfer:p.click('#csv')
        file=transfer.value
        assert file.suggested_filename=='APEX_'+('Stan_'if release else 'P01_')+k+'.csv'
        blob=file.path().read_bytes();file.delete()
        mat=list(csv.reader(io.StringIO(blob.decode('utf-8-sig'))))
        assert len(mat)==track['n']+1 and len(mat[0])==7
        for i,r in enumerate(mat[1:]):
            assert len(r)==7
            ref=[track['t0']+.005*i,track['track'][i],*track['s'][i],*track['contact'][i]]
            assert all(abs(float(a)-v)<1e-7 for a,v in zip(r,ref)),(i,k,r,ref)
        p.click('#peak')
        j=max(range(track['n']),key=lambda n:max(track['s'][n]))
        assert int(p.input_value('#frame'))==j
        for n in [j,0,track['n']-1]:
            if n!=j:setvalue(p,'#frame',n)
            assert abs(float(label(p,'#timecode').split()[0])-track['t0']-.005*n)<1.e-7
            assert all(abs(float(label(p,'#val'+str(i)))-v)<.05001 for i,v in enumerate(track['s'][n]))
        seen.append(dict(track=k,n=track['n'],peak=j,hash=digest(blob)))
        if k=='L16_L_disk':
            go(p,'#lab');shotpx(p,'buffered')
        if k=='M14_U_box':
            go(p,'#lab');shotpx(p,'doseLab')
        print(k,track['n'],j,flush=True)
    assert '1.5894' in label(p,'#detailRead')
    go(p,'#lab');shotpx(p,'release_end')
    key(p,'#mode','gait');assert not p.locator('#lawField').is_hidden()
    assert len({x['hash']for x in seen})==38
    return dict(renderer=web[0],parts=web[1],tracks=seen)
def bending(p):
    go(p,'#bend')
    import numpy as np
    cases=0;worst=0.;fv={}
    for region in ['Thigh','Shank']:
        p.select_option('#bendPart',region)
        masks={b:data(k+'_shapes')['Right'+region][b]for b,k in zip('SVWLB',['V15','V15','W15','L16','B17'])}
        for angle,force in [(45,0),(0,0),(360,600),(217,-580),(19,120),(320,0)]:
            setvalue(p,'#bendAngle',angle);setvalue(p,'#bendForce',force)
            observed=p.eval_on_selector_all('#slices strong','els=>els.map(e=>+e.dataset.mpa)')
            assert len(observed)==5 and all(observed[0]>x for x in observed[1:])
            for (name,mask),z in zip(masks.items(),observed):
                d=float(mask['pitch']);points=np.argwhere(np.array([list(row)for row in reversed(mask['rows'])])=='1')
                phi=(points-points.mean(0))*[d,-d]
                r=np.deg2rad(angle);M=50000.*np.array([np.cos(r),np.sin(r)])
                expected=np.abs(phi@np.linalg.solve(phi.T@phi*d**2,M)+force*1000/(len(phi)*d**2)).max()/1.e6
                worst=max(worst,abs(z-expected));cases+=1
                assert abs(z-expected)<1.e-8,(region,angle,name,z,expected)
        fv[region]=label(p,'#limitBend')
    assert '0.102%'in fv['Thigh']and'0.408%'in fv['Shank']
    p.click('#bendReset')
    assert label(p,'#bendDeg')=='45°' and p.input_value('#bendPart')=='Thigh'
    go(p,'#bend');shotpx(p,'bend')
    p.click('#bendReplay')
    assert p.get_attribute('#mode [data-key=shear]','aria-pressed')=='true'and p.get_attribute('#forms [data-key=B]','aria-pressed')=='true'
    p.click('#mode [data-key=gait]')
    print('Beam',cases,'calculations',worst,flush=True)
    return dict(checks=cases,max_abs_MPa=worst)
def film(p):
    go(p,'#filmOpen')
    p.eval_on_selector('#film','v=>v.muted=true')
    p.click('#filmOpen')
    p.wait_for_function("()=>document.getElementById('film').currentTime>0.1")
    p.eval_on_selector('#film',"""v=>{v.pause();for(const t of v.textTracks)t.mode='hidden';v.currentTime=32}""")
    p.wait_for_function("()=>{let v=document.getElementById('film');return v.readyState>=2&&!v.seeking&&[...v.textTracks].every(t=>t.cues?.length>0)}")
    dims=p.eval_on_selector('#film','v=>[v.duration,v.videoWidth,v.videoHeight,[...v.textTracks].map(t=>[t.language,t.cues.length])]')
    assert dims[:3]==[52,1920,1080]and [q[0]for q in dims[3]]==['en','zh'],dims
    p.keyboard.press('Escape');assert p.locator('#screen').is_hidden()
    return dims
def phone(p):
    sized(p,390)
    go(p,'#pairMode')
    key(p,'#pairMode','commonR')
    assert frac(p,'#leadCount')==[9,64]
    p.locator('.twoways').scroll_into_view_if_needed();shotpx(p,'control_phone')
    go(p,'#lab')
    p.wait_for_function("()=>!document.getElementById('play').disabled")
    p.click('#lateral')
    key(p,'#mode','dose');key(p,'#forms','U')
    assert '12.22' in label(p,'#detailRead')
    go(p,'#lab');shotpx(p,'doseLab_phone')
    cdp=p.context.new_cdp_session(p)
    cdp.send('Emulation.setTouchEmulationEnabled',{'enabled':True,'maxTouchPoints':2})
    b=p.locator('#skeleton').bounding_box();x=b['x']+b['width']/2;y=b['y']+b['height']/2
    def two(t,d):
        cdp.send('Input.dispatchTouchEvent',dict(type=t,touchPoints=[{'x':x+k*d,'y':y,'id':i+1}for i,k in enumerate([-1,1])]if d else[]))
    before=digest(p.locator('#skeleton').screenshot())
    two('touchStart',32);two('touchMove',48);two('touchMove',68);two('touchEnd',0)
    assert label(p,'#viewTitle')=='Custom view'
    assert digest(p.locator('#skeleton').screenshot())!=before
    shotpx(p,'pinch_phone')
    for w in (360,414,768,820,1100,1440):sized(p,w)
    return True
def links(p,errors):
    total=0
    for rel in ['index.html','press.html','check.html','figures/index.html']:
        if rel!='index.html':load(p,rel,errors)
        for ref in p.eval_on_selector_all('a[href]','els=>els.map(e=>e.href)'):
            z=urlparse(ref)
            if z.scheme=='https':continue
            assert z.scheme=='file',ref
            dst=Path(url2pathname(z.path))
            assert dst.resolve().is_relative_to(PUB.resolve())and dst.is_file(),ref
            if z.fragment and dst.suffix=='.html':
                assert ('id="'+unquote(z.fragment)+'"')in dst.read_text('utf8'),ref
            total+=1
        for w in [375,1540]:sized(p,w)
        if rel=='check.html':
            for d in p.locator('details summary').all():d.click()
            sized(p,390)
    return total
def main():
    t=time.perf_counter();errors=[];r={'files':evidence()}
    with browser(1480,976) as p:
        load(p,'index.html',errors)
        assert not errors,errors
        for name,action in [('data',xscore),('prediction',forecast),('decision',decision),('lab',replay),('bending',bending),('film',film),('mobile',phone)]:
            print('Verifying',name,flush=True)
            r[name]=action(p)
            assert not errors,errors
        if not PROOF:r['links']=links(p,errors)
    assert not errors,errors
    r['seconds']=time.perf_counter()-t;r['network_requests']=0;r['errors']=errors
    writej((CACHE/'preview_press.json')if PROOF else(LOG/'publication_acceptance.json'),r)
    print(r,flush=True)
if __name__=='__main__':main()