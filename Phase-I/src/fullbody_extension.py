"""Long replays of every geometry-repaired survivor. Repeat the same 192-design test with local components.
Configuration and ID selection are frozen before the axes and radius sensitivities.
"""
from fullbody import *
def main():
    A,names=ids()
    ix=[0]+[int(r['index']) for r in readtab(RES/'ode_selection.csv')]
    idmap={str(names[i]):i for i in ix}
    repaired=readtab(P/'relaxed.csv')
    short=readtab(P/'short.csv')
    succeeded=[r['tag'] for r in repaired if r['pass']=='True']
    stagedir=P/'extension';stagedir.mkdir(exist_ok=True)
    t=time.perf_counter()
    lens0('4')
    def pack(tag,test,local=True,long=False,relax=False,diag=False):
        opts=dict(solver='local' if local else 'published',relax=relax)
        if diag:opts['threshold']=400.
        return A[:,idmap[tag]],tag,stagedir/test,10. if long else 0.,50,opts
    results={}
    with Meter('extension') as m:
        def group(key,jobs):
            if not jobs:return []
            m.stage=key
            results[key]=rows=group_jobs(jobs,stagedir/(key+'.csv'),16)
            return [r['tag'] for r in rows if r['pass']]
        # Geometry does not depend on the reporting convention. No second probe for rejected inputs.
        plain=[r['tag'] for r in short if r['reason']!='initial_geometry']
        secondary=[r['tag'] for r in repaired if r['reason']!='initial_geometry']
        group('repaired_ten',[pack(n,'repaired_ten',False,True,True) for n in succeeded])
        win=group('local_two',[pack(n,'local_two') for n in plain])
        win2=group('local_repaired_two',[pack(n,'local_repaired_two',True,False,True) for n in secondary])
        group('local_ten',[pack(n,'local_ten',True,True) for n in set(win+['Stan'])])
        group('local_repaired_ten',[pack(n,'local_repaired_ten',True,True,True) for n in sorted(set(win2+succeeded))])
        group('repaired_observe',[pack(n,'repaired_observe',False,True,True,True) for n in succeeded])
    d={k:dict(runs=len(rows),passed=[r['tag'] for r in rows if r['pass']],steps=int(sum(r['steps'] for r in rows)),reasons=dict(Counter(r['reason'] for r in rows))) for k,rows in results.items()}
    writej(stagedir/'summary.json',dict(groups=d,wall_s=time.perf_counter()-t,all_steps=sum(r['steps'] for r in d.values()),routable=len(plain)-1,routable_after_repair=len(secondary)))
    checkpoint('extension',**d)
    print(d)
if __name__=='__main__':main()
