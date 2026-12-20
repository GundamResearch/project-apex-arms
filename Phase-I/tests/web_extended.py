"""Verify additional cycles, non-square pixel layout, units and return links."""
from web_review import *
def test():
    t=time.perf_counter()
    checks=[]
    with browser() as page:
        errors,web=load(page)
        js=page.evaluate
        def ready():page.wait_for_function("()=>$('busy').hidden && S.rec===anim(S.id).clips[S.test] && S.view.last===S.id")
        for model,choices in js('Object.entries(cfg.motionExtras).map(([k,v])=>[k,Object.keys(v.clips)])'):
            page.select_option('#animal',model);ready()
            for test in choices:
                page.select_option('#motion',test);ready()
                a=js("""async()=>{const d=S.clip,r=S.rec;
                   let worst=0,ds=0;
                   const sections=await loadData('sections_'+S.id+'_'+S.test);
                   for(const axis of ['p','l'])for(let j=0;j<6;j++){
                      const b=sections['B'+j],e=sections['e'+j],L=sections[axis+j],n=sections.info[j];
                      const dx=n.size,dy=n.sy;
                      if(Math.abs(dx*dy*n.N-n.area)>1e-9)throw new Error('area');
                      const max=sections['max'+axis+j];let hi=0;
                      for(let i=0;i<max.length;i+=3)hi=Math.max(hi,Math.abs(max[i]+max[i+1]+max[i+2]));
                      worst=Math.max(worst,Math.abs(hi-r[axis].MPa[j]));
                      for(let i=0;i<d.t.length;i++){
                         let bnd=0;
                         for(const u of e)bnd=Math.max(bnd,Math.abs(b[3*u]*L[3*i]+b[3*u+1]*L[3*i+1]+b[3*u+2]*L[3*i+2]));
                         ds=Math.max(ds,Math.abs(bnd-d[axis][i*6+j]))
                      }
                   }
                   return {model:S.id,test:S.test,frames:d.t.length,maxError:worst,maxTimeError:ds,rig:S.view.objects.length,position:S.view.profile.a};
                }""")
                assert a['maxError']<.0001 and a['maxTimeError']<.0001 and len(a.pop('position'))==30 and a['rig']==21
                assert a['frames']==2001 and a['model']==model and a['test']==test
                checks.append(a)
                page.click('#axes [data-key=l]');js("()=>{go(2.5151);selectShaft(1)}")
                if model=='RC3B' and test=='S4_disk':shot(page,'rcgait')
                page.click('#openLab')
                page.wait_for_function("k=>$('secAnimal').value===k",arg=model+'_'+test)
                assert js("Number($('secScrub').value)")==503
                page.select_option('#secBone','2')
                if model=='RC3B' and test=='S4_disk':
                    shot(page,'rcsection')
                    page.set_viewport_size(dict(width=390,height=864));shot(page,'rcmobile',True)
                    assert js('document.documentElement.scrollWidth')==390
                    page.set_viewport_size(dict(width=1480,height=938))
                    rows=records('#secCSV',page);assert len(rows)==2001
                page.click('#backToGait');ready()
                assert js('[S.id,S.test,S.mode,S.selected]')==[model,test,'l',2]
        page.select_option('#animal','F20');ready()
        assert js('S.test')=='nominal'
        assert not errors and not web
    result=dict(animations=len(checks),frames=sum(r['frames'] for r in checks),values=sum(r['frames']*12 for r in checks),
        peak_error_MPa=max(v['maxError'] for v in checks),frame_error_MPa=max(v['maxTimeError'] for v in checks),
        seconds=time.perf_counter()-t,errors=errors,outbound=web)
    print(result)
    writej(LOG/'offline_extend_test.json',dict(**result,details=checks))
if __name__=='__main__':test()