"""Compare every time-panel download and dot to its source decision."""
from press_accept import *
import csv,io
def run():
    with gzip.open(PUB/'data/TimeLock_pairs.csv.gz','rt',encoding='ascii')as f:
        ref={(r['body'],float(r['anchor_mm']),float(r['read_mm']),r['case']):(int(r['both']),int(r['original']))for r in csv.DictReader(f)}
    assert len(ref)==10368
    errors=[];seen=set();dots=0;changes=0
    widths=[320,360,390,540,620,720,890,970,1120,1330,1530]
    with browser(1450,970)as p:
        load(p,'index.html',errors);p.set_default_timeout(13500)
        go(p,'#timing')
        assert p.locator('.tPane strong').all_text_contents()==['0','24','64']
        p.locator('#tToggle').click()
        assert p.locator('.tPane strong').all_text_contents()==['5','10','44']
        for w in widths:
            sized(p,w)
            assert p.evaluate("()=>[...document.querySelectorAll('#timing .tPane,#timing .tControls,#timing .tLegend')].every(n=>n.scrollWidth<=n.clientWidth+1)"),w
            if w in [390,1530,320]:
                go(p,'#timing');shotpx(p,'times'+str(w))
        for b in 'BL':
            p.select_option('#tDesign',b)
            for i in range(9):
                p.select_option('#tAnchor',str(i))
                visible=p.evaluate("()=>[...document.querySelectorAll('.tGrid i')].map(el=>[+el.classList.contains('pass'),+el.classList.contains('changed')])")
                assert len(visible)==192
                p.wait_for_timeout(215)
                with p.expect_download(timeout=6500)as event:p.locator('#tSave').click()
                down=event.value;rows=list(csv.DictReader(io.StringIO(down.path().read_text('utf8'))));down.delete()
                assert len(rows)==576
                for idx,r in enumerate(rows):
                    key=b,i*.625,(idx//64)*.625,r['case']
                    assert (r['build'],float(r['anchor_mm']),float(r['read_mm']),r['case'])==key
                    assert key not in seen;seen.add(key)
                    yes,old=ref[key]
                    assert float(r['mesh_mm'])==.625 and [int(r[x])for x in ['both_lower','free_time_both_lower','changed']]==[yes,old,int(yes!=old)]
                    if idx<192:
                        assert visible[idx]==[yes,int(yes!=old)]
                        dots+=1
                    changes+=int(yes!=old)
    assert set(ref)==seen and changes==202 and not errors,errors
    q=dict(settings=18,decisions=len(seen),changes=changes,markers=dots,widths=widths,errors=errors)
    writej(LOG/'timing_web.json',q);print(q)
if __name__=='__main__':run()
