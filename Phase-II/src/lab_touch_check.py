"""CO8. Compare scripted and user-facing choices and the real rendered frames."""
from lab_preview import *
from io_apex import *
import numpy as np
from urllib.parse import urlparse,unquote
LIB=Path(os.environ['APEX_LIB'])
TABLE=OUT/'object/allocation/axis_choice/apposition/precision/browser.csv'
def trial_check(p,raw):
    keys=('stop','shoulder','elbow','wrist','norm','x','y','z','support')
    expected=np.array([[float(r[k]) for k in keys] for r in raw])
    got=np.array(p.evaluate("""rows=>rows.map(([name,m,e])=>{
      const v=APEX.senseTrial(name,m,e,true);
      return [v.stop,...v.trial.t,v.trial.net,...v.endpoint,v.path[0][11]];
    })""",[[r['name'],float(r['kg']),int(r['delta'])] for r in raw]))
    assert got.shape==expected.shape and np.isfinite(got).all()
    err=float(abs(got-expected).max())
    assert err<1e-10,err
    test=p.evaluate("""()=>{
      let n=0,keep=0,swap=0,flips=0;
      for(let m=300;m<=800;m++)for(let d=-10;d<=10;d++){
        let last='';for(const k of [-25,0,25]){
          const y=APEX.senseDecide(m/10,d,k);
          if(y.key==='keep'){keep++;if(m>730)throw Error('too heavy');}
          else{swap++;if(m<700)throw Error('too light');}
          if(last&&y.key!==last){
            if(last==='keep')throw Error('wrong direction');
            flips++;
          }
          if(y.key!==((y.first.stop+k/100>=46.45)?'keep':'swap'))throw Error('inconsistent rule');
          if(y.first.path[0][14]!==0||y.first.path[0][13]!==45||y.result.path[0][11]!==0)throw Error('reaction');
          n++;last=y.key;
        }
      }
      return {n,keep,swap,flips};
    }""")
    assert test['n']==501*21*3 and test['flips']>0
    return err,test
def verify(folder=None):
    s=Launch();raw=readcsv(TABLE);out=[]
    try:
        for w,h,text in [(1312,882,'sense=71.5'),(390,844,'lang=zh&sense=71.5'),(320,747,'software&sense=71.5')]:
            p=s.tab(w,h);visit(p,'reach',text,folder)
            err,count=trial_check(p,raw)
            high=0.;n=0
            assert p.evaluate("document.querySelector('#probeMass').value")=='71.5'
            for k,g,m,decision in [(-25,0,71.5,'swap'),(25,0,71.5,'keep'),(-25,10,70,'keep'),(25,-10,73,'swap'),(-25,-10,30,'keep'),(25,10,80,'swap')]:
                p.locator('#openSense').click()
                p.locator(f'[data-samplekg="{m}"]').click()
                actual=p.evaluate("""([x,t])=>{
                   for(let [id,v] of [['sensorBias',x],['axisBias',t]]){
                     const a=document.getElementById(id);a.value=v;a.dispatchEvent(new Event('input'));
                   }
                   return [APEX.current.sense.active.key,document.body.scrollWidth]
                }""",[k,g])
                assert actual==[decision,w],actual
                for part in ['Touch','Hold']:
                    p.locator('#run'+part).click()
                    result=p.evaluate("""()=>{
                      const c=APEX.current,z=c.record,v=z.path;
                      let a=0,b=0,d=0;
                      for(const j of [0,11,32,63,85,114,120,139,183,239,240]){
                        const scrub=document.querySelector('#scrub');scrub.value=j;scrub.dispatchEvent(new Event('input'));
                        if(c.frame.i!==j)throw Error('scrub');
                        a=Math.max(a,c.rig.verify());b=Math.max(b,Math.abs(v[j][11]+2*v[j][14]-z.kg*9.80665));
                        if(j>120)for(let l=2;l<5;l++)d=Math.max(d,Math.abs(v[j][l]-v[120][l]));
                      }
                      return [a,b,d,z.definition,z.kg,z.response,z.deviation,z.path[240][11],document.body.scrollWidth];
                    }""")
                    assert result[3:7]==['probe' if part=='Touch' else decision,m,decision,g]
                    assert result[1]<1.e-10 and result[2]<1.e-11 and result[-1]==w
                    assert abs(result[7]-(m*9.80665 if part=='Touch' else 0.))<1.e-9
                    high=max(high,result[0]);n+=11
                    if k==25 and m==71.5 and not folder and part=='Hold':snap(p,'loadSense'+str(w))
                    if part=='Touch':p.locator('#openSense').click()
            assert n==132 and high<2.e-6
            p.locator('#lang').click();p.wait_for_selector('body[data-loaded="reach"]')
            assert p.evaluate('APEX.current.record.definition')=='swap'
            p.locator('#openSense').click();p.locator('#senseReset').click()
            assert p.evaluate("['probeMass','sensorBias','axisBias'].map(id=>+document.getElementById(id).value)")==[71.5,0,0]
            out.append(dict(width=w,query=text,numeric=len(raw),policy=count,solver_error=err,display_error=high,frames=n))
            print(out[-1],flush=True);p.close()
        assert not s.alarms and not s.requests
        assert not [u for u in s.resources if u.startswith(('http:','https:'))]
        put(LIB/'Validation/touch.json',dict(results=out,materials=sha(TABLE),portable=bool(folder),solver=sha(ROOT/'lab/app/touch.js')))
    finally:
        if s.alarms or s.requests:print(s.alarms,s.requests)
        s.close()
if __name__=='__main__':verify(sys.argv[1] if len(sys.argv)>1 else None)
