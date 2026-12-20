"""CR8. Exclusion across a critical effort transition."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'referee'))
from model import *
from negative import Disk,Counter,perf_counter
from multiprocessing import get_context
from math import sin,radians
LIMIT=os.environ.get('APEX_ELBOW_MIN','188.830')
if not (Path(__file__).resolve().parent/'SHA256.tsv').is_file():
    from io_apex import OUT,put,get,dump
    BASE=OUT/'object/allocation/axis_choice/apposition/size/threshold'/('l'+LIMIT.replace(".",""))
class Limit(Disk):
    def elbow(self,a,t,high):
        from negative import fast_cube
        T=around(a,t)
        rate=T(cross(self.axis,minus(fast_cube(high,self.r),self.E)))
        effort=inner(rate,self.F)+T(cross(self.axis,self.G))[2]
        cap=H(LIMIT)
        return (effort<-cap and rate[1]<0) or (effort>cap and rate[1]>0)
def screen(rig,points,lo,hi,mm="10",force="1.025",h="0.1",depth=68,stopat=1200000,echo=0):
    t0=perf_counter()
    assert Fraction(lo)<Fraction(hi)
    f=Limit(rig,points,lo,hi,mm,force)
    f.F=weights(80,force)
    w=H(h)
    assert 0<w<20
    k=0;n=0;deep=0;reason=Counter()
    todo=[(0,0,0,0,points,points,points,points)]
    area=0
    D=20-w
    @lru_cache(maxsize=4096)
    def tbox(k,i):
        s=D/(1<<k)
        d=continuous(s*i,s*(i+1))
        return (d-w,d+w),(float(s),max(.001,sin(radians(float((d+w).upper())))))
    @lru_cache(maxsize=8192)
    def qbox(k,i):
        s=H(360)/(1<<k)
        return continuous(s*i,s*(i+1))
    where=None
    while todo:
        g,i,j,l,lp,hp,lm,hm=todo.pop()
        n+=1
        deep=max(deep,g+j)
        (a,b),(s,v)=tbox(g,i)
        q=qbox(j,l)
        why,lp,hp=f.test(specified(rig.base,b,q),lp,hp)
        if not why:
            why,lm,hm=f.test(specified(rig.base,a,q),lm,hm)
            why=-why
        if not why:
            for az in (47,20,14,174,173,162,225,214,208,203,1,215,30,160,45,200) if g+j>=27 else ():
                ray=specified(rig.base,(a+b)/2,q)
                t=specified(rig.base,(a+b)/2+90,q)
                perp=specified(rig.base,90,q+90)
                radial=plus(times(deg(az).cos(),t),times(deg(az).sin(),perp))
                axis=plus(times(deg(w).cos(),ray),times(deg(w).sin(),radial))
                why,*_=f.test(axis,points,points)
                if why:
                    why+=10*az
                    break
        if why:
            reason[why]+=1
            area+=1<<(depth-g-j)
            k+=1
        elif g+j==depth:
            where=[g,i,j,l,str((a+b)/2),str(q)]
            break
        else:
            if s*1.15>=360*v/(1<<j):
                for o in [1,0]:todo.append((g+1,2*i+o,j,l,lp,hp,lm,hm))
            else:
                for o in [1,0]:todo.append((g,i,j+1,2*l+o,lp,hp,lm,hm))
        if echo and n%echo==0:print(n,(a+b)/2,q,len(todo),reason,round(perf_counter()-t0,2),flush=True)
        if n>=stopat:break
    ok=not todo and where is None
    if ok:assert area==1<<depth and 2*k==n+1
    return dict(size0=str(lo),size1=str(hi),kg=80,cap_Nm=LIMIT,gap=mm,squeeze=force,half_deg=h,arithmetic=ctx.prec,n=len(points),excluded=int(ok),nodes=n,leaves=k,deep=deep,
           area=str(Fraction(area,1<<depth)),depth=depth,ambiguity=where,pending=len(todo),why=dict(reason),seconds=round(perf_counter()-t0,4))
def refined():
    a=Rig()
    _,h=raw()
    extra=json.loads((Path(__file__).resolve().parent/'threshold_points.json').read_text('utf-8'))
    a.make_sites(dict(h,pairs=np.vstack([h['pairs'],np.array(extra,'i8')])))
    return a
def init(bits):
    global rig,points
    ctx.prec=bits;rig=refined();points=rig.subset(16 if bits<200 else 20)
def run(pair):
    lo,hi=pair
    p=BASE/f'forbid_{lo}_{hi}_{ctx.prec}.json'
    if p.exists():return get(p)
    result=screen(rig,points,lo,hi)
    put(p,result)
    return result
def main(pairs,bits=(144,224)):
    BASE.mkdir(exist_ok=True,parents=True)
    for b in bits:
        with get_context('spawn').Pool(min(len(pairs),int(os.getenv('APEX_JOBS','6'))),initializer=init,initargs=(b,)) as pool:
            for r in pool.imap_unordered(run,pairs):
                print(b,r['size0'],r['size1'],r['excluded'],r['nodes'],r['seconds'],flush=True)
if __name__=='__main__':
    from itertools import combinations
    if len(sys.argv)>1:main([tuple(s.split(':')) for s in sys.argv[1:]])
    else:
        cues=['30','46.004842','58.362286','69.748571','80']
        pairs=[(str(max(Fraction(30),Fraction(a)-1)),str(min(Fraction(80),Fraction(b)+1))) for a,b in combinations(cues,2)]
        main([(format(float(a.split('/')[0])/int(a.split('/')[1]),'.6f') if '/' in a else a,format(float(b.split('/')[0])/int(b.split('/')[1]),'.6f') if '/' in b else b) for a,b in pairs])

