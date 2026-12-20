"""CT. Main movement experiments and route checks."""
from route_cross import *
from crossed_panel import execute
class Tracker(Coupled):
    def run(self,*a,**q):
        test=self.p['alternates'][self.regime]
        h=super().run(*a,**q)
        v=h['snapshot'][:,:,:,[FIELDS[k+'.arrival'] for k in GUILDS]].sum((0,1,2))
        if test['mode']==IS:assert v[0]==0
        if test['rest']==IS:assert np.all(v[1:]==0)
        self.moved.append(v.astype('i8').tolist())
        return h
def first(s,p,off,n):
    s.moved=[]
    x,y,z=initial(s,p,off,n)
    return x,y,z|dict(checked_movements=s.moved)
def second(s,p,off,n,v,hist,r):
    s.moved=[]
    a,b=intervention(s,p,off,n,v,hist,r)
    return a,b|dict(checked_movements=s.moved)
def validate():
    out=[]
    for key in ['residents_still','residents_open','focal_still','focal_open','widely']:
        p=dict(getplans())[key]
        s=Tracker()
        a,b,c=first(s,p,0,32)
        assert b['valid'].any()
        if key=='widely':assert b['geography'].shape[:3]==(2,32,4) and np.all(b['geography'][:,:,0]==5)
        m=np.array(c['checked_movements'])
        assert m[1].sum()>0
        if key=='residents_still':assert m[1,0]==0 and np.all(m[1,1:]>0)
        if key=='focal_still':assert m[1,0]>0 and np.all(m[1,1:]==0)
        out.append(dict(group=key,recorded=m.tolist(),formed=int(b['valid'].sum())))
        print(out[-1],flush=True)
    put(CQ/CT/'arrival_tests.json',out)
if __name__=='__main__':
    assert len(get(CQ/CT/'checks.json'))==7
    validate()
    execute(list(getplans()),CT,Tracker,first,second)