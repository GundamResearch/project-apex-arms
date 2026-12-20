"""Final witnesses and exact checks for CO7. Include an inconclusive search trace."""
from cap_cases import *
from io_apex import dump
MORE2=dict(
  midA=('19.9','306','.1',30,74,'9.5'),
  midB=('7.95','310.5','.1',62,79,'9.5'),
  midC=('6.275','317','.1',67,80,'9.5'),
  softA=('19.7','312','.1',30,74,10,'1.001'),
  softB=('7.85','328','.1',62,79,10,'1.001'),
  softC=('6.525','333.5','.1',67,80,10,'1.001'))
PLAN.update(MORE2)
def summarize(bits=(192,136)):
    allp=[];log=[]
    for b in bits:
        for k in PLAN:
            z=BASE/f'{k}_{b}.json'
            if not z.exists():
                q=BASE/f'{k}_{b}_pending.json'
                assert q.exists()
                log.append(dict(key=k,bits=b,pass_all=False))
                continue
            u=get(z)
            assert u['complete'] and u['positive']['complete'] and len(u['spacing'])==2 and all(x['complete'] for x in u['spacing'])
            assert len(u['sweep'])==6
            log.append(dict(key=k,bits=b,pass_all=True))
            allp.append(dict(**{j:u[j] for j in ('name','precision','d','q','half_deg','low','high','force','gap_nm','stop','margin','seconds')},
                    mass_cells=u['positive']['leaves'],boxes=sum(x['tests'] for x in u['spacing']),
                    separation=sum(x['projections'] for x in u['spacing']),axial=u['positive']['min_axial']))
    dump(BASE/'witnesses.csv',allp)
    dump(BASE/'computed.csv',log)
    assert all(r['pass_all'] or r['key']=='hold_spare' for r in log)
    def menu(label,keys,e,g,h,m='1.025'):
        L=list(keys.split())
        for b in bits:
            s=[next(i for i in allp if i['name']==k and i['precision']==b) for k in L]
            switches=[(F(p['high'])+F(q['low']))/2 for p,q in zip(s,s[1:])]
            assert all(i<j for i,j in zip(switches,switches[1:]))
            assert F(s[0]['low'])==30 and F(s[-1]['high'])==80
            for j,u in enumerate(s):
                assert F(u['half_deg'])>=exact(h) and F(u['gap_nm'])>=exact(g)*10**6 and exact(u['force'])>=exact(m)
                if j:assert F(u['low'])<=switches[j-1]-exact(e)
                if j<len(s)-1:assert F(u['high'])>=switches[j]+exact(e)
        return dict(label=label,actions=keys,k=len(L),switch_kg=' '.join(map(str,switches)),cue=e,gap=g,tilt=h,min_reserve=m)
    z=[menu('narrow cue','control_small control_large','1.5',10,'.1'),
       menu('narrow movement','hold_tip hold_l1 hold_l2 hold_end',6,10,'.02'),
       menu('loose gap','hold_tip hold_nine',6,9,'.02'),
       menu('relief in gap','midA midB midC',6,'9.5','.1'),
       menu('relief in force','softA softB softC',6,10,'.1','1.001')]
    dump(BASE/'policies.csv',z)
    for r in z:print(r)
if __name__=='__main__':
    for b in [192,136]:make(b)
    summarize()
