"""CT. Two routing matrices with identical selection and indexing to CQ."""
from exchange import *
from functools import lru_cache
from moments import cpu,ptr,ct
from community import KERNELS
from pathlib import Path
import sys
CT='circulation'
IS='isolated';OPEN='free';NATIVE='native'
PROGRAMS={
 'again':(IS,OPEN,IS,OPEN,40),
 'focal_still':(IS,OPEN,IS,IS,40),
 'focal_open':(IS,OPEN,OPEN,OPEN,40),
 'residents_still':(IS,IS,IS,OPEN,40),
 'residents_open':(OPEN,OPEN,IS,OPEN,40),
 'widely':(IS,OPEN,IS,OPEN,5),
 'widely_focal':(IS,OPEN,IS,IS,5),
 'mask':(IS,NATIVE,IS,NATIVE,40),
 'cost':(NATIVE,OPEN,NATIVE,OPEN,40)}
def getplans():
    for i,(name,(a,b,x,y,n)) in enumerate(PROGRAMS.items()):
        yield name,plan('routes',i+31,pairs=3584 if not i else 2048)|dict(name=name,
            alternates=[dict(mode=lo,rest=hi) for lo,hi in [(a,x),(b,y)]],
            starting=n,version=sha(ROOT/'src/route_cross.py'))
@lru_cache(maxsize=4)
def split(t,c,d,device,vector):
    text=rewrite(program(('assay.h','arena.h','ledger.h','snapshot.h'),False,t,c,d))
    assert text.count('const R *path=mig+w*DEM*DEM;')==1
    text=text.replace('const R *path=mig+w*DEM*DEM;','const R *path=mig+(w+(k==0?0:groups/(4*DEM)))*DEM*DEM;')
    if device:return gpu(text,['recruit'])[0]
    lib=cpu(text,vector)
    f=lib.recruit;f.restype=None
    return f
class Coupled(Expression):
    def __init__(self,device=True):
        super().__init__(device=device)
        self.kernels=self.kernels.copy()
        self.kernels['recruit']=split(self.turns,self.cap,self.d,device,True)
        self.p=None
    def allocate(self,w,clock=1):
        self.path=None
        super().allocate(w,clock)
        assert self.p and self.p['name'] and self.d==8
        pre=w[0].seed>=self.p['start']+self.p['pre_add']
        # Use variant names only to disambiguate which resident mask goes with a repeated focal mask.
        alternate=self.p['alternates'][self.regime]
        assert all(z.mode==alternate['mode'] for z in w)
        if pre and self.p['starting']==5:
            assert int(self.pop[:,:,0].sum())==40*self.w
            self.pop[:,:,0]=5
            self.call('start_life',self.z*6*self.cap,self.recipe,self.pop,self.seeds,self.params,self.pool)
        path=maps(w[0].force,alternate['rest'],DEFAULT['disp'],clock,self.cells)[1]
        self.path=self.xp.concatenate((self.road,self.xp.broadcast_to(self.xp.asarray(path)[:,None],self.road.shape)),axis=1)
        return self
    def call(self,key,size,*data,**kw):
        if key=='recruit':
            data=list(data);data[5]=self.path[self.index]
        return super().call(key,size,*data,**kw)
    def set(self,p):
        self.p=p;self.regime=0
        return self
    def allocate_prior(self):
        self.regime=0;self.initializing=True
    def allocate_trial(self,f):
        self.regime=f;self.initializing=False
    def run(self,*args,**kw):
        z=super().run(*args,**kw)
        if self.initializing:self.regime+=1
        return z
def initial(s,p,off,n):
    s.set(p);s.allocate_prior()
    return prior(s,p,off,n)
def intervention(s,p,off,n,v,cohort,states):
    s.allocate_trial(v['F'])
    return insert(s,p,off,n,v,cohort,states)
def qa():
    # Compare the original CQ engine with each split under equal masks.
    start=perf_counter()
    reports=[]
    for i,name in enumerate(['again','residents_still','focal_still','widely','mask','cost','null']):
        p=dict(getplans())[name if name!='null' else 'again'].copy()
        p['start']=CAMPAIGN+100000*(52+i)
        if name=='null':p['ctrl']={'mut':0.,'spread':0.}
        panels=[];n=6
        for f in [Coupled(False),Coupled(True)]+([Expression()] if name in ['again','mask','cost'] else []):
            split_mode=isinstance(f,Coupled)
            v,a,b=(initial if split_mode else prior)(f,p,0,n)
            archive=[a];matched={}
            if name=='widely':assert (a['count'][:,:,0,0]==40).all()
            for ex in cells():
                if i not in [0,1,6] and ex['D']==2:continue
                z,meta=(intervention if split_mode else insert)(f,p,0,n,ex,a,v)
                if name=='null':
                    for k in ['traits','count','last','expected']:
                        np.testing.assert_array_equal(z[k],matched.setdefault((ex['R'],ex['F'],k),z[k]))
                if name=='residents_still':
                    np.testing.assert_array_equal(z['expected'],matched.setdefault((ex['R'],ex['D']),z['expected']))
                    assert not z['last'][:,1:,0].any()
                archive.append(z)
            panels.append(archive)
        err=max(checks(a,b) for a,b in zip(*panels[:2]))
        if len(panels)>2:assert max(checks(a,b) for a,b in zip(*panels[1:]))==0.
        rep=dict(test=name,worlds=n*(len(panels[0])+1),eligible=int(panels[0][0]['valid'].sum()),cpu_error=err,
             same_program=len(panels)>2,seconds=perf_counter()-start)
        reports.append(rep)
        print(rep,flush=True)
    put(CQ/CT/'checks.json',reports)
if __name__=='__main__':qa()