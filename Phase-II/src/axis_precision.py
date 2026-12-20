"""CO7. One-shot exclusions for bounded directional error and ambiguous cues."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'referee'))
from model import *
from negative import Disk,Counter,perf_counter
from multiprocessing import get_context
from math import sin,radians
if not (Path(__file__).resolve().parent/'SHA256.tsv').is_file():
    from io_apex import OUT,put,get,dump
    BASE=OUT/'object/allocation/axis_choice/apposition/precision'
def screen(rig,points,lo,mm,force,h,depth=51,stopat=300000,echo=0):
    t0=perf_counter()
    one=lo=='80'
    f=Disk(rig,points,lo if not one else '79','80',mm,force)
    if one:f.lo=f.hi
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
    return dict(kg=str(lo),kg_max='80',gap=mm,squeeze=force,half_deg=h,arithmetic=ctx.prec,n=len(points),excluded=int(ok),nodes=n,leaves=k,deep=deep,
           area=str(Fraction(area,1<<depth)),depth=depth,ambiguity=where,pending=len(todo),why=dict(reason),seconds=round(perf_counter()-t0,4))
def init(bits):
    global rig,points
    ctx.prec=bits;rig=Rig();points=rig.subset(16 if bits<200 else 20)
def run(case):
    lo,mm,f,h=case
    p=BASE/f'e{h}_{mm}_{lo}_{f}_{ctx.prec}.json'
    if p.exists():return get(p)
    result=screen(rig,points,*case)
    put(p,result)
    return result
def cases():
    for mm,force in [('10','1.025'),('9.5','1.025'),('9','1.025'),('10','1.001')]:
        for h in ['0.05','0.1','0.25','0.5','1']:
            yield '68',mm,force,h
    for h in ['0.1','0.25','0.5','1','2']:
        yield '80','10','1.025',h
def main(what='base',panel=None,bits=(144,224)):
    plan=list(cases() if panel is None else panel)
    for b in bits:
        BASE.mkdir(exist_ok=True,parents=True)
        T=[]
        with get_context('spawn').Pool(min(len(plan),int(os.getenv('APEX_JOBS','6'))),init,(b,)) as pool:
            for x in pool.imap_unordered(run,plan):
                T.append(x)
                print(b,x['kg'],x['gap'],x['squeeze'],x['half_deg'],x['excluded'],x['nodes'],x['seconds'],flush=True)
        dump(BASE/f'{what}_{b}.csv',sorted(T,key=lambda x:(x['kg'],x['gap'],x['squeeze'],float(x['half_deg']))))
if __name__=='__main__':
    if 'BASE' not in globals():raise SystemExit('In this kit use python observe.py instead.')
    main()
