"""Full denominators, mesh checks and allocation sensitivity of six-input readouts."""
from shape21 import *
from collections import defaultdict
from report21 import CELLS
def histories(study):
    return [r for tag in ['core','fine','sensitivity']for r in csvin(f'26_{study}_{tag}_peaks.csv')]
def summarize(study):
    rows=histories(study)
    tab=defaultdict(list)
    for r in rows:
        k=(r['arm'],r['case'],r['body'],r['law'],r['region'],float(r['nu']),r['share'],int(r['n']))
        tab[k].append(r)
    assert all(len(group)==2 for group in tab.values())
    limit={k:max(float(v['peak'])for v in group) for k,group in tab.items()}
    arms=['N','K']if study==24 else ['K','U']
    designs=['C'] if study==24 else (['C','T25','R25']if study==25 else (['D27','E27','W27','F27'] if study==27 else ['F27','H30','G31','X31','Z31']))
    cases=csvin(f'live{study}/settings.csv')
    groups=('main','wide')if study==24 else(('absolute',)if study==25 else(('duty',)if study==27 else('coupled',)))
    comp=[];summary=[];conv=[]
    def key(r):return r['arm'],r['case'],r['body'],r['law'],r['shaft']
    for u,v in [(2048,4096),(4096,8192)]:
        blocks=[{key(r):r for r in rows if r['nu']=='0.3'and r['share']=='area'and int(r['n'])==n}for n in (u,v)]
        for b in ['S15',*designs]:
            for j in REGIONS.values():
                keys=[k for k in blocks[1]if k[2]==b and blocks[1][k]['region']==j]
                h=np.array([[float(cur[k]['peak'])for k in keys]for cur in blocks])
                moved=sum(blocks[0][k]['step']!=blocks[1][k]['step']for k in keys)
                conv.append(dict(study=study,body=b,region=j,res0=u,res1=v,series=len(keys),
                      max_MPa=abs(h[0]-h[1]).max(),max_relative=abs(h[0]/h[1]-1.).max(),changed_step=moved,
                      interior=sum(int(blocks[1][k]['interior'])for k in keys)))
    for arm,group,b in itertools.product(arms,groups,designs):
        sel=[q for q in cases if (q['group']==group if study==24 else True) and (
            arm==arms[0]or int(q['position']if study==24 else q['extra'])==1)]
        plans=[(.3,'area',2048),(.3,'area',4096)]
        if arm==arms[0]:plans+=[(.3,'area',8192),(.15,'area',2048),(.45,'area',2048),(.3,'large',2048),(.3,'equal',2048),(.3,'inertia',2048)]
        for nu,rule,n in plans:
            tag=dict(study=study,arm=arm,group=group,body=b,nu=nu,share=rule,n=n)
            scores=[]
            for cfg in sel:
                c=cfg['case'];x=[];y=[];q=[]
                for j,g in CELLS:
                    a=(arm,c,'S15',g,j,nu,rule if j=='shank'else'area',n)
                    d=(arm,c,b,g,j,nu,rule if j=='shank'else'area',n)
                    if a not in limit or d not in limit:break
                    x.append(limit[a]);y.append(limit[d]);q.append(y[-1]/x[-1])
                if len(q)<4:continue
                item=dict(**tag,case=c,block=int(cfg['block']),pass4=int(max(q)<1),
                    worst=max(q),thigh=max(q[:2]),shank=max(q[2:]),S=max(x),test=max(y),whole=max(y)/max(x),
                    limiting='_'.join(CELLS[np.argmax(q)]),
                    **{j+'_'+l:t for (j,l),t in zip(CELLS,q)})
                scores.append(item);comp.append(item)
            if not scores:continue
            v=lambda key:np.array([r[key]for r in scores])
            summary.append(dict(**tag,N=len(sel),observed=len(scores),pass4=sum(v('pass4')),lower_whole=sum(v('whole')<1.),
                         thigh=sum(v('thigh')<1),shank=sum(v('shank')<1),median_worst=np.median(v('worst')),
                         maximum=max(v('worst')),med_thigh=np.median(v('thigh')),med_shank=np.median(v('shank')),
                         med_S=np.median(v('S')),med_test=np.median(v('test')),med_whole=np.median(v('whole')),
                         safe2=sum(v('test')<=100.),nearest=min(abs(v('worst')-1.))))
    csvout(f'26_{study}_convergence.csv',conv)
    csvout(f'26_{study}_cases.csv',comp)
    csvout(f'26_{study}_summary.csv',summary)
    print(study,'maximum relative grid difference',max(float(r['max_relative'])for r in conv),
           'interior',sum(int(r['interior'])for r in rows))
    for r in summary:
        if r['n']==2048 and r['arm']==arms[0] and r['group']!='wide':
            print(r['body'],r['group'],r['nu'],r['share'],r['pass4'],'of',r['N'],'median worst %.4f maximum %.4f'%(r['median_worst'],r['maximum']))
if __name__=='__main__':summarize(int(sys.argv[1]))
