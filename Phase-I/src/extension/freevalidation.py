"""Freeze a compact engineering panel, then test transfer without re-tuning."""
from frontal import *
import cue
STAGES=['elastic','tuning','pads','torsion','cue0','cue1']
def select(stage):
    rows=readtab(BASE/(stage+'.csv'))
    out=[]
    for i in sorted({int(r['number'])for r in rows}):
        sub=[r for r in rows if int(r['number'])==i]
        assert len(sub)==2 and {r['law']for r in sub}=={'box','disk'}
        if any(int(x['nonconv'])or int(x['route'])for x in sub):continue
        out.append((min(float(r['posture'])for r in sub),-i))
    best,i=max(out)
    path=BASE/stage/f'{-i:05}_Stan-H0_P_box_original'/'commands.json'
    return dict(name=stage,number=-i,minimum=best,sha=sha(path),
                params={k:v for k,v in readj(path).items()if k in ('H','c','pad','pin')})
def setup():
    controls=[dict(name='plain',params=dict(c=None,H=parent(0).tolist())),dict(name='launch626',params=dict(c=None,H=parent(626).tolist()))]
    controls.extend(map(select,STAGES))
    u=controls[-1]['params'];assert len(u['H'])==257
    controls.extend([dict(name='noHip',params=dict(c=None,H=u['H'])),dict(name='noSchedule',params=dict(c=u['c'],H=u['H'][:15])),
      dict(name='noFeedback',params=dict(c=u['c'],H=u['H'][:3]+[0.]*12+u['H'][15:]))])
    assert len(controls)==11
    return dict(controls=controls,n=176,models=launch.ANIMALS,band=['P','Q'],modes=['original','balanced'],laws=['box','disk'],
        selector=sha(__file__),driver=sha(BASE.parents[1]/'src/extension/frontal.py'),plan=sha(ROOT/'docs/Balance.md'),
        training={s:sha(BASE/(s+'.csv'))for s in STAGES},target=10.)
def challenge(n):
    cue.set_engine()
    obj=setup();dest=BASE/'selection.json'
    if dest.exists():assert obj==readj(dest)
    else:
        assert not (BASE/'transfer').exists()
        writej(dest,obj);checkpoint('balance_choice',sha=sha(dest),n=obj['n'])
    jobs=[]
    for i,q in enumerate(obj['controls']):
        print(i,q['name'],q.get('number'),q.get('minimum'),flush=True)
        prm=q['params']
        for b,band,m,l in itertools.product(obj['models'],obj['band'],obj['modes'],obj['laws']):
            H=prm['H']
            if len(H)==15 and 'pin'not in prm:H=np.r_[H,1.12,PERIOD/3.,np.zeros(240)]
            rec=item('transfer',i,c=prm['c'],H=H,model=b,band=band,law=l,mode=m,target=10.,record=True)
            for flag in ['pin','pad']:
                if flag in prm:rec[flag]=np.array(prm[flag])
            jobs.append(rec)
    assert len(jobs)==obj['n']
    results=run(jobs,n,'transfer',False)
    for i,q in enumerate(obj['controls']):
        s=[r for r in results if r['number']==i]
        print(q['name'],min(r['posture']for r in s),statistics.median(r['posture']for r in s),max(r['posture']for r in s),sum(r['success']for r in s))
        if 'minimum'in q:
            a=[r['posture']for r in s if r['model']=='Stan-H0'and r['band']=='P'and r['mode']=='original']
            assert abs(min(a)-q['minimum'])<1.e-7,(q['name'],a,q['minimum'])
if __name__=='__main__':challenge(int(sys.argv[1])if len(sys.argv)>1 else 9)