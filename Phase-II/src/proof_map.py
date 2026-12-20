"""Export entire subdivisions, including excluded portions, for a proof illustration."""
from io_apex import *
import sys,gzip
sys.path.insert(0,str(ROOT/'src/referee'))
from negative import *
from verify import NEGATIVE
CO=OUT/'object/allocation/axis_choice/apposition'
REF=CO.parent/'referee'
def enumerate_map(name):
    ctx.prec=144
    r=Rig();pts=r.subset(16);e=next(a for a in NEGATIVE if a[0]==name)
    a=Disk(r,pts,*e[1:])
    records=[]
    R2=deg(20).sin()**2
    @lru_cache(maxsize=4096)
    def coord(k,i):
        w=H('.7')/(1<<k)
        return (w*i-H('.35')).union(w*(i+1)-H('.35'))
    stack=[(0,0,0,pts,pts)]
    area=Fraction(0);leaf=0;n=0
    while stack:
        k,i,j,p,q=stack.pop();n+=1
        x,y=coord(k,i),coord(k,j)
        if x*x+y*y>R2:why=6
        else:why,p,q=a.test(disk(r.base,x,y),p,q)
        if why:
            area+=Fraction(1,4**k);leaf+=1
            records.append([k,i,j,why])
        else:
            assert k<22
            for o in [1,0]:
                for z in [1,0]:stack.append((k+1,i*2+o,j*2+z,p,q))
    assert area==1 and 4*leaf==3*n+1
    t=next(x for x in get(REF/'disc_144.json')['tests'] if x['test']==name)
    assert t['nodes']==n and t['leaves']==leaf
    out=dict(test=t,columns=['depth','i','j','reason'],leaves=records)
    (REF/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(out).encode('utf-8'),mtime=0))
    print(name,n,leaf,max(k for k,*_ in records),flush=True)
if __name__=='__main__':
    for n in ['unspaced','wall1','pivot1','in2','out3']:enumerate_map(n)
