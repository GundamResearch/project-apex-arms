"""Compare the browser's independent pose and force solver with every slider entry."""
from lab_preview import *
from io_apex import *
import numpy as np
from pathlib import Path
LIB=Path(os.environ['APEX_LIB'])
C=OUT/'object/allocation/axis_choice/repertoire/continuous_mass'
QUERY="""()=>{
  const out=[];
  for(const [d,[a,b]] of Object.entries(APX_COVER.panel)){
    for(let k=Math.round(a*10); k<=Math.round(b*10); k++){
      const x=APEX.coverTrial(+d,k/10,true);
      out.push([+d,k/10,x.stop,...x.trial.t,x.trial.net]);
    }
  }
  return out;
}"""
def verify(folder=None):
    s=Launch();files=readcsv(C/'screen.csv');doc=[]
    expected=np.array([[float(x[k]) for k in ('tilt','kg','stop','shoulder','elbow','wrist','norm')] for x in files])
    def order(y):return y[np.lexsort((y[:,1],y[:,0]))]
    try:
        for w,h,q in [(1340,820,'pair=70&axis=6'),(390,844,'lang=zh&pair=70&axis=20'),(342,740,'lang=zh&software&pair=30')]:
            p=s.tab(w,h)
            visit(p,'reach',q,folder)
            assert p.evaluate('()=>APEX.current.record.provenance')=='CN2'
            got=np.array(p.evaluate(QUERY))
            residual=abs(order(expected)-order(got))
            assert np.isfinite(got).all() and residual.max()<2e-10
            hi=0.;poses=0;motion=0.
            for case in get(LIB/'Source/two_axes.json')['cases']:
                d,k=case['tilt'],case['kg']
                actual=p.evaluate('(v)=>APEX.coverTrial(...v).path',[d,k])
                check=float(np.max(abs(np.asarray(actual)-np.asarray(case['path']))))
                assert check<1.e-8,check
                motion=max(motion,check)
                p.locator('#openPair').click()
                mode='grid' if d in (4,8) else 'fine'
                p.locator(f'#coverSet button[data-key="{mode}"]').click()
                p.locator(f'[data-mass="{k}"]').click()
                p.locator(f'#axesResults button[data-tilt="{d}"]').click()
                assert p.evaluate('()=>[APEX.current.record.tilt,APEX.current.record.kg]')==[d,k]
                assert p.evaluate('()=>document.body.scrollWidth')==w
                for i in (0,10,64,111,120,170,240):
                    err=p.evaluate("""(j)=>{
                        const slider=document.querySelector('#rail input[type="range"]');
                        slider.value=j;slider.dispatchEvent(new Event('input'));
                        if(APEX.current.frame.i!==j)throw Error('seek');
                        return APEX.current.rig.verify();
                    }""",i)
                    hi=max(hi,err);poses+=1
            assert hi<2.e-6 and poses==42
            doc.append(dict(width=w,query=q,max_move_error=motion,poses=poses,max_view_error=hi,states=len(got),max_solver_error=float(residual.max())))
            p.close()
            print(doc[-1],flush=True)
        assert not s.requests and not s.alarms
        assert not [u for u in s.resources if u.startswith(('http:','https:'))]
        put(LIB/'Validation/coverage.json',dict(results=doc,proof_input=sha(C/'screen.csv'),solver=sha(ROOT/'lab/app/cover.js')))
    finally:
        if s.alarms or s.requests:print(s.alarms,s.requests)
        s.close()
if __name__=='__main__':verify(sys.argv[1] if len(sys.argv)>1 else None)