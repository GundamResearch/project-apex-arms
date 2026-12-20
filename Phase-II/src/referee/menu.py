"""Decision certificates with rational costs, distances and observations.
The scalar cue can be adversarially wrong within an absolute radius e kg.
The loaded trajectory stops at first contact. Only the axis is selected here.
"""
from fractions import Fraction as Q
from itertools import combinations
from positive import ACTIONS
from verify import NEGATIVE,store
from model import ctx
def eligible(minimum,squeeze):
    return {k:(Q(a),Q(b)) for k,a,b,g,h in NEGATIVE if Q(g)<=minimum and Q(h)<=squeeze}
def cases():
    # label, minimum e, maximum e, minimum gap, maximum gap, minimum squeeze
    # multiplier, policy (or None for impossible), a clique of observed cues
    return [
      ('two','0','3.2','0','10.01','1.025','light heavy',('30','80')),
      ('three','3.5625','5.6','10','10.01','1.025','light bridge heavy',('30','70.8125','80')),
      ('four','6','6','10','10.03','1.025','fine step chain last',('30','68.375','73.25','80')),
      ('four-primary','6','6','10','10.01','1.025','light bridge connector heavy',('30','68.375','73.25','80')),
      ('no-cue','6.375',None,'10',None,'1.025',None,('73.625',)),
      ('less-room','0','6.1','0','9','1.025','light nine',('30','80')),
      ('between','6','6','9.5','9.89','1.025','light bridge room',('30','69.5','80')),
      ('over','6',None,'10.1',None,'1.025',None,('74',)),
      ('low-reserve','6','6','10','10','1.001','light bridge relax',('30','69.75','80'))]
def certificate(row):
    label,e0,e1,g0,g1,level,policy,observations=row
    r=Q(e0);g=Q(g0);reserve=Q(level)
    ranges=eligible(g,reserve)
    def required(u):
        return (max(Q(30),u-r),min(Q(80),u+r))
    def in_pair(m,c,d):
        return any(required(v)[0]<=m<=required(v)[1] for v in (c,d))
    def conflict(c,d):
        voters=[]
        for k,(m,n) in ranges.items():
            if in_pair(m,c,d) and in_pair(n,c,d):voters.append(k)
        assert voters,(label,c,d)
        return dict(observed=[str(c),str(d)],forbidden=voters)
    values=list(map(Q,observations))
    assert all(required(u)[0]<=required(u)[1] for u in values)
    result=dict(label=label,error_kg=[e0,e1],space_mm=[g0,g1],min_squeeze=level,
                exact_count=len(values) if policy else None,actions=[],clique=[])
    if not policy:
        assert len(values)==1
        result['clique']=[conflict(values[0],values[0])]
        return result
    for c,d in combinations(values,2):result['clique'].append(conflict(c,d))
    names=policy.split()
    assert len(values)==len(names)
    assert Q(e1)>=r and Q(g1)>=g
    e=Q(e1);right=Q(30)-e
    required_mass=[]
    for k in names:
        _,_,lo,hi,m,p=ACTIONS[k]
        assert Q(p)>=Q(g1) and Q(m)>=reserve
        x,y=Q(lo),Q(hi)
        assert 30<=x<y<=80
        first=x+e if x>30 else 30-e
        last=y-e if y<80 else 80+e
        assert first<=right and last>=right,(label,k,right,first,last)
        right=last
        required_mass.append((x,y))
        result['actions'].append(dict(name=k,mass=[lo,hi],safe_cue=[str(first),str(last)]))
    assert right==80+e
    switches=[(a[1]+b[0])/2 for a,b in zip(required_mass,required_mass[1:])]
    assert all(s<t for s,t in zip(switches,switches[1:]))
    for i,s in enumerate(switches):
        assert s+e<=required_mass[i][1] and s-e>=required_mass[i+1][0]
    result['switches_kg']=list(map(str,switches))
    return result
def graph():
    table=[certificate(r) for r in cases()]
    for k in table:
        print(k['label'],k['exact_count'] or 'impossible',k.get('switches_kg',''),flush=True)
    store('menu',table)
    return table
if __name__=='__main__':graph()
