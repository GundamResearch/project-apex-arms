"""Apply exactly the 25b head-to-head scoring and path audit to 31b.
The material areas and radial geometry now depend on the package.
"""
from study31 import *
import read25 as r
import post24
import time26 as s
from flex26 import Six,Flex
from freeze31 import map31,decode,SCALE
from shape21 import flat,props
from functools import lru_cache
def mapped(path):
    if isinstance(path,str):return path.replace('25b_', '31b_')
    return path
def save31(path,rows):
    if str(path) in ('25b_cells.csv','25b_summary.csv','25b_pairs.csv'):
        for row in rows:row['group']='coupled'
    csvout(mapped(path),rows)
def focus31():
    bind31()
    post24.L=L31
    r.DATA25=DATA31;r.DESIGNS=DESIGNS31
    r.path25=path31;r.fixed25=fixed31;r.settings25=settings31
    r.csvout=save31
    r.csvin=lambda p:csvin(mapped(p))
    r.Meter=lambda t,v:Meter(mapped(t),v)
    r.polar25.cache_clear()
    for b in DESIGNS31:
        for j in (5,3):
            d=fixed31(b,j)
            f=post24.boundary(d)[2]
            assert np.max(np.r_[1/d['A'],abs(f).max(axis=0)*[1,1,np.sqrt(3.)]]/L31)<1.
class NewSix(Six):
    def __init__(self,b,j,nu=.30,n=4096):
        self.b=b;self.j=j;self.nu=nu;self.n=n
        self.fine=max(8192,n)
        assert self.fine%n==0
        spec=map31(b,j)
        sec=decode(spec)
        self.A,ct,self.I=props(flat(sec))
        assert abs(ct)<1.e-7
        self.parts=[Flex(p,u['radius']/SCALE,nu,self.fine) for p,u in zip(sec,spec['maps'])]
        self.J=sum(q.J for q in self.parts)
        self.a=np.array([q.area/self.A for q in self.parts])
        self.h=np.stack([q.moments+np.array([-q.c.imag,q.c.real])for q in self.parts])
        assert abs(self.a.sum()-1)<1.e-9
    def matrices(self,layers=9,rule='area',divide=True):
        # Solve the fields at 8192 angular samples, then evaluate the nested sub-grids.
        z,f=super().matrices(layers,rule,divide)
        h=self.fine//self.n
        return z[::h].copy(), f[::h].copy()
def six31(scope):
    s.LIVE25=DATA31
    s.Six=NewSix
    # Determine the axial scale from the exact section for each batch,
    # including the recorded physical axial load in the result.
    f=s.take26
    original=s.AREAS.copy()
    s.AREAS=original.copy()
    def adjusted(v,w,j):
        b=v[0]['body']
        assert all(t['body']==b for t in v)
        s.AREAS[j]=fixed31(b,j)['A']
        return f(v,w,j)
    s.take26=adjusted
    s.run26(31,scope)
def validate31():
    rows=[]
    for b,j in itertools.product(DESIGNS31,(5,3)):
        r.polar25(b,j)
        for nu in (.15,.30,.45):
            u=NewSix(b,j,nu,4096)
            rows+=u.audit()
    csvout('31b_balance.csv',rows)
    print('physical balance',len(rows),max(q['force']for q in rows),max(q['twist']for q in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['score','paths','audit','summarize','balance','core','fine','sensitivity'])
    p.add_argument('--jobs',type=int,default=10);a=p.parse_args()
    focus31()
    if a.task=='score':r.score25()
    elif a.task=='paths':r.paths25(a.jobs)
    elif a.task=='summarize':r.summarize25()
    elif a.task=='audit':r.repairs25()
    elif a.task=='balance':validate31()
    else:six31(a.task)
