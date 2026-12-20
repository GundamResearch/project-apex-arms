"""Check actual file navigation, independent JavaScript fields and export, including the clean ZIP."""
from web_lab import *
from common import RES,readtab,sha,readj
def run():
    base=Path(os.environ.get('APEX_WEB_ROOT',ROOT/'lab'))
    assert sha(base/'exchange.html')==readj(RES/'paired_loads/viewer.json')['sha']
    with browser(1430,944)as p:
        errors,web=load(p)
        p.click('[data-tab="evidence"]');p.click('#studyNav [data-key="integrated"]')
        p.wait_for_selector('#jxExchange')
        with p.expect_popup()as other:p.click('#jxExchange')
        q=other.value;q.wait_for_load_state('load')
        assert q.url==(base/'exchange.html').as_uri(),q.url
        q.on('pageerror',lambda e:errors.append(str(e)))
        q.on('request',lambda r:web.append(r.url)if r.url.startswith(('https:','http:'))else None)
        assert q.locator('canvas').count()==3
        for w in [1440,1024,960,770,690,655,441,390,360,320]:
            q.set_viewport_size({'width':w,'height':958});q.wait_for_timeout(130)
            assert q.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),w
            if w in [1440,390]:shot(q,'exchange_'+str(w),True)
        q.set_viewport_size({'width':1440,'height':988})
        def trace(v):return (v['case'],v['law'],v['section'])
        ref={(*trace(v),v['state']):v for v in readtab(RES/'paired_loads/hybrids.csv')}
        terms={trace(v):v for v in readtab(RES/'paired_loads/terms.csv')}
        blocks=q.evaluate("""()=>Object.values(pack.data).map(d=>({s:decomposition(d),states:states.map(k=>{
           let v=d[k],r=field(v);return [v,Math.abs(r.tip.s),r.a.length]})}))""")
        diff=0.;attr=0.;n=0;pixels=0
        for block in blocks:
            for r,v,sz in block['states']:
                s=ref[(*trace(r),r['state'])]
                for name,val in r.items():
                    assert s[name]==val if isinstance(val,str)else float(s[name])==val
                n+=1;pixels+=sz;diff=max(diff,abs(v-float(s['peak'])))
            for k,val in zip(['load','shape','area'],block['s']):
                attr=max(attr,abs(val-float(terms[trace(r)][k])))
        assert n==672 and diff<1.e-7 and attr<1.e-9
        q.locator('#case').select_option('Q31')
        def hit(key,val):q.click('#'+key+' [data-key="'+val+'"]')
        hit('law','disk')
        for key in ['thigh','shank','tarsus']:
            hit('segment',key)
            for m in [format(i,'03b')for i in range(8)]:
                hit('matrix',m)
                assert q.locator('.amt b').nth(1).inner_text()==format(float(ref['Q31','disk',key,m]['peak']),'.2f')
        hit('load','0');hit('shape','1');hit('area','0')
        assert q.evaluate('cfg.bits')=='010'
        with q.expect_download()as d:q.click('#save')
        rows=readtab(d.value.path());d.value.delete()
        assert len(rows)==8
        for row in rows:
            key=(*trace(row),row['state'][1:]);r=ref[key]
            assert float(row['force_N'])==float(r['force_N'])and float(row['peak'])==float(r['peak'])
        q.click('#reset')
        assert q.evaluate('cfg.id')=='P05'and q.evaluate('cfg.segment')=='shank'
        q.evaluate("""()=>{let el=document.querySelector('canvas'),tip=field(set()['000']).tip,z=(Math.min(el.clientWidth,el.clientHeight)-19)/2/pack.extent;
        let b=el.getBoundingClientRect();el.dispatchEvent(new PointerEvent('pointerdown',{clientX:b.x+b.width/2+tip.x*z,clientY:b.y+b.height/2-tip.y*z}))}""")
        assert 'MPa'in q.locator('#pointer').inner_text()
        assert not errors and not web,(errors,web)
        info=dict(sha=sha(base/'exchange.html'),fields=n,material_pixels=pixels,max_error_MPa=diff,attribution_error_MPa=attr,csv=8,widths=10,errors=errors,network=web)
        writej(LOG/'web_exchange.json',info);print(info)
if __name__=='__main__':run()
