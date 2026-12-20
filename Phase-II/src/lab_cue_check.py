"""CO browser tests. Use every min/max and tenth kg in each loaded action file."""
from lab_preview import *
from io_apex import *
import numpy as np
from urllib.parse import urlparse,unquote
LIB=Path(os.environ['APEX_LIB'])
TABLE=OUT/'object/allocation/axis_choice/apposition/spacing/decision/browser.csv'
def query(p,files):
    def expected(x):return [float(x[k]) for k in ('stop','shoulder','elbow','wrist','norm','x','y','z')]
    a=np.array(list(map(expected,files)))
    b=np.array(p.evaluate("""rows=>rows.map(([key,m])=>{
      const z=APEX.cueTrial(key,m,true);
      return [z.stop,...z.trial.t,z.trial.net,...z.endpoint];
    })""",[[x['name'],float(x['kg'])] for x in files]))
    assert a.shape==b.shape and np.isfinite(b).all()
    err=float(np.max(abs(a-b)));assert err<2e-10
    # Exhaust all readings, for all five configurations; no recall of any hidden mass.
    summary=p.evaluate("""()=>{
        const z=[];for(let j=0;j<5;j++){
          const counts={};for(let i=300;i<=800;i++){
            const q=APEX.cuePolicy(j,i/10);
            if(q.key){
                if(q.r.low>q.lo||q.r.high<q.hi||q.n!==i/10)throw Error('coverage');
                counts[q.key]=(counts[q.key]||0)+1;
            }else if(j!==3||q.n!==74)throw Error('ambiguity');
          }
          z.push(counts);
        }return z;
    }""")
    assert [len(c) for c in summary]==[2,3,4,0,3]
    return err,summary
def verify(folder=None):
    s=Launch();files=readcsv(TABLE);out=[]
    try:
        for w,h,q in [(1312,830,'cue=74'),(390,844,'lang=zh&cue=68'),(320,742,'software&cue=73.4')]:
            p=s.tab(w,h);visit(p,'reach',q,folder)
            err,stats=query(p,files)
            href=p.locator('#cueKit').evaluate('a=>a.href')
            path=Path(unquote(urlparse(href).path[1:] if os.name=='nt' else urlparse(href).path))
            assert sha(path)==sha(LIB/'outputs/APEX Referee.zip')
            high=0.;n=0
            for key in [0,1,2,3,4]:
                p.locator('#openCue').click()
                pick=2 if key==4 else key
                p.locator(f'#spacingCO button[data-key="{pick}"]').click()
                assert p.evaluate('document.body.scrollWidth')==w
                if key==3:
                    assert p.locator('#cueKg').is_disabled() and not p.locator('button[data-true]').count()
                    p.locator('#cueReset').click();continue
                if key==4:p.locator('#relaxedCO').check()
                for expect in [68,80]:
                    p.locator('[data-read="74"]').click()
                    p.locator(f'#cueRetry button[data-true="{expect}"]').click()
                    assert p.evaluate('()=>[APEX.current.record.provenance,APEX.current.record.kg,APEX.current.record.reading]')==['CO',expect,74]
                    assert p.evaluate('document.body.scrollWidth')==w
                    for i in [0,17,59,103,120,169,240]:
                        v=p.evaluate("""i=>{
                            const c=APEX.current,slider=document.querySelector('#scrub');
                            slider.value=i;slider.dispatchEvent(new Event('input'));
                            if(c.frame.i!==i)throw Error('frame');
                            return c.rig.verify();
                        }""",i)
                        high=max(high,v);n+=1
                    p.locator('#openCue').click()
            p.locator('#lang').click();p.wait_for_selector('body[data-loaded="reach"]')
            assert p.evaluate('()=>APEX.current.record.provenance')=='CO'
            assert n==56 and high<2.e-6
            out.append(dict(width=w,query=q,certified=len(files),policy_counts=stats,solver_error=err,display_error=high,frames=n))
            print(w,len(files),err,n,high,flush=True);p.close()
        assert not s.alarms and not s.requests
        assert not [u for u in s.resources if u.startswith(('http:','https:'))]
        put(LIB/'Validation/cue.json',dict(results=out,materials=sha(TABLE),portable=bool(folder),solver=sha(ROOT/'lab/app/uncertainty.js')))
    finally:
        if s.alarms or s.requests:print(s.alarms,s.requests)
        s.close()
if __name__=='__main__':verify(sys.argv[1] if len(sys.argv)>1 else None)
