"""CP1g. Independent scalar likelihood recursion and extreme-policy tests."""
from cue_frontier import *
def ability(index):
    x,_=gather('calibration',index,'success')
    return tuple(tuple((tuple(int(i) for i in np.flatnonzero(t)),int(t.sum())) for t in np.unique(v,axis=0))
                 for v in x.transpose(1,2,0))
def early(index,T=24):
    z=ability(index)
    @lru_cache(None)
    def rec(remaining,h):
        if not h or not remaining:return 0
        value=0
        for seq in z:
            p=max(v for _,v in seq);best=-1
            for win,count in seq:
                if count!=p:continue
                good=tuple(i for i in remaining if i in win)
                bad=tuple(i for i in remaining if i not in win)
                best=max(best,len(good)*6**(h-1)+rec(good,h-1)+rec(bad,h-1))
            value+=best
        return value
    return rec(tuple(range(5)),T)
def mixture(index,T,a=1,b=2):
    z=ability(index)
    prior=a*5**(T-1)
    cost=b-a
    top=sum(max(w for _,w in row) for row in z)
    const=[prior*6**i for i in range(T+1)]
    rand=[cost*30**i for i in range(T+1)]
    @lru_cache(None)
    def partition(remaining,win):
        return tuple(i for i in remaining if i in win),tuple(i for i in remaining if i not in win)
    @lru_cache(None)
    def pair(remaining,history,h):
        if not h:return 0
        if not remaining:return history*h*top*rand[h-1]
        value=0
        for seq in z:
            best=-1
            for win,n in seq:
                y,no=partition(remaining,win)
                returned=const[h-1]*len(y)+rand[h-1]*history*n
                returned+=pair(y,history*n,h-1)+pair(no,history*(5-n),h-1)
                if returned>best:best=returned
            value+=best
        return value
    x=pair(tuple(range(5)),1,T)
    states=pair.cache_info().currsize
    pair.cache_clear()
    return x,states
def test(arg):
    j,T=arg;t=perf_counter()
    q=get(tag(j,T))['envelopes']
    assert q[str(T)][0][0]==early(j,T)
    rows=[]
    for h in (4,6,T) if j in (2,3,4,5,9,75,164) else (4,6):
        z=q[str(h)]
        for a,b in [(1,10),(1,2),(9,10)] if h<=6 else [(1,2)]:
            out,states=mixture(j,h,a,b)
            expected=max(x*a*(5**(h-1))+y*(b-a) for x,y in z)
            assert out==expected,(j,h,a,b,out,expected)
            rows.append(dict(build=j,h=h,a=a,b=b,optimal=out,expected=expected,visited=states))
    return j,rows,perf_counter()-t
def check_all(T=24):
    t=perf_counter();r=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('APEX_JOBS','4'))) as pool:
        fs=[pool.submit(test,(j,T)) for j in range(165)]
        for j,f in enumerate(as_completed(fs)):
            i,z,dt=f.result();r+=z
            if not j%20 or dt>3.:print('check',j+1,i,len(z),round(dt,2),round(perf_counter()-t,2),flush=True)
    dump(BASE/f'check_{T}.csv',sorted(r,key=lambda q:(q['build'],q['h'],q['a'])))
    print('supports',len(r),sum(z['visited'] for z in r),round(perf_counter()-t,2),flush=True)
if __name__=='__main__':check_all()
