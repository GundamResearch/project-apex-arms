"""CP1h. Construct a minimax-regret policy directly and propagate both environments."""
from frontier_check import *
import csv,gzip,zlib,json
from pathlib import Path
CENTER=BASE/'laws'
N=24
def goal():
    z=pd.read_csv(BASE/'tradeoffs_24.csv')
    r=z[z.trials==N].iloc[0];i=int(r.minimax_index)
    with gzip.open(BASE/'profile_24.csv.gz','rt') as f:
        rows=[(int(u['constant']),int(u['iid'])) for j,u in enumerate(csv.DictReader(f)) if j in (i,i+1)]
    (x0,y0),(x1,y1)=rows
    prior=F(y0-y1,(x1-x0)*5**23+y0-y1)
    return prior,rows
def actions(j):
    u,_=gather('calibration',j,'success')
    return tuple(tuple(sum(1<<k for k,ok in enumerate(v) if ok) for v in group) for group in u.transpose(1,2,0))
def build(returns,prior,direction):
    S=prior.numerator*5**(N-1);I=prior.denominator-prior.numerator
    possible=tuple(tuple(sorted(set(x))) for x in returns)
    preferred=[{k:min((i for i,r in enumerate(row) if r==k),key=lambda i:(abs(i-5),i)) for k in set(row)}
               for row in returns]
    pow1=tuple(6**i for i in range(N+1));pow2=tuple(30**i for i in range(N+1))
    full=31
    margins=[max(t.bit_count() for t in z) for z in possible]
    always={}
    for b in range(32):
        offered=[]
        for i,row in enumerate(possible):
            alive=0
            for m in row:alive|=m&b
            common=[k for k in row if k.bit_count()==margins[i] and (k&b)==alive]
            if not common:break
            offered.append(min(common,key=lambda k:(abs(preferred[i][k]-5),preferred[i][k])))
        else:always[b]=(sum((k&b).bit_count() for k in offered),sum(margins),tuple(offered))
    assert 0 in always
    @lru_cache(None)
    def result(n,b,w):
        if not n:return 0,0,()
        if b in always:
            s,f,r=always[b]
            return s*n*pow1[n-1],f*n*pow2[n-1],r
        xx=yy=0;dec=[];known={}
        for c,masks in enumerate(possible):
            best=None;action=None
            for k in masks:
                if k not in known:
                    pos=b&k;neg=b^pos;v=k.bit_count()
                    a,d,_=result(n-1,pos,v*w);p,r,_=result(n-1,neg,(5-v)*w)
                    x=pos.bit_count()*pow1[n-1]+a+p
                    y=v*pow2[n-1]+v*d+(5-v)*r
                    known[k]=x,y,S*x+I*w*y
                x,y,value=known[k]
                rank=(value,direction*x,(b&k).bit_count(),k.bit_count(),-abs(preferred[c][k]-5),-preferred[c][k])
                if best is None or rank>best:
                    action=k;best=rank
            xx+=known[action][0];yy+=known[action][1];dec.append(action)
        return xx,yy,tuple(dec)
    x,y,_=result(N,full,1)
    book={};seen=[(N,full,1)];visit=set(seen)
    for h,b,w in seen:
        if h==0:continue
        z=result(h,b,w)[2]
        choices=[p[k] for p,k in zip(preferred,z)]
        book[h,b,w]=choices
        for k in z:
            for test in (k,k^full):
                if test:
                    b1=b&test;w1=1 if b1 in always else test.bit_count()*w
                    node=(h-1,b1,w1)
                    if node not in visit:visit.add(node);seen.append(node)
    nodes=result.cache_info().currsize
    result.cache_clear()
    return (x,y),book,nodes,set(always)
def validate(law,response,auto,event):
    # Exact forward histories. Store actual hidden type for each-step sequences.
    f=Counter({(i,31,1):1 for i in range(5)})
    s=0;seq=[];samples=0
    for t in range(N):
        if (event=='iid' and t) or (event=='redraw' and t==12):
            m=Counter()
            for (i,b,w),z in f.items():m[b,w]+=z
            f=Counter({(i,b,w):z for (b,w),z in m.items() for i in range(5)})
            s*=5
        if event=='reverse' and t==12:f=Counter({(4-i,b,w):z for (i,b,w),z in f.items()})
        out=Counter();gain=0
        for (i,b,w),z in f.items():
            samples+=1
            for c,a in enumerate(law[N-t,b,w]):
                k=response[c][a];yes=(k>>i)&1
                if yes:gain+=z
                view=k if yes else 31^k
                b0=b&view
                w0=1 if b0 in auto else w*view.bit_count()
                out[i,b0,w0]+=z
        denom=sum(out.values())
        assert denom==6*sum(f.values())
        f=out;seq.append((gain,denom));s=s*6+gain
    return dict(total=s,den=N*denom,steps=seq,states=samples)
def path(j):return CENTER/f'e{j:03d}.bin'
def info(j):
    return json.loads(zlib.decompress(path(j).read_bytes()))
def trial(job):
    j,p,pk=job
    target=path(j)
    if target.exists():
        z=info(j)
        assert z['design']==pk and z['index']==j
        return j,z['seconds'],False
    t=perf_counter();resp=actions(j)
    raw=get(tag(j,N))['envelopes'][str(N)]
    r=p.numerator*5**(N-1);s=p.denominator-p.numerator
    allowed=max(r*x+s*y for x,y in raw)
    ends=sorted(set((x,y) for x,y in raw if r*x+s*y==allowed))
    assert 1<=len(ends)<=2
    out=[]
    for direction,(x0,y0) in zip([1,-1],reversed(ends)):
        (x,y),book,states,wild=build(resp,p,direction)
        assert (x,y)==(x0,y0),(j,x,y,x0,y0)
        m={env:validate(book,resp,wild,env) for env in ['constant','iid','redraw','reverse']}
        assert m['constant']['total']==x and m['iid']['total']==y
        out.append(dict(end=direction,control=[list(k)+a for k,a in sorted(book.items())],
                   auto=sorted(wild),nodes=states,x=x,y=y,results=m))
    dur=perf_counter()-t
    q=dict(index=j,prior=str(p),post=out,surface=resp,seconds=dur,design=pk)
    tmp=target.with_suffix('.tmp')
    tmp.write_bytes(zlib.compress(json.dumps(q,separators=(',',':')).encode(),6))
    tmp.replace(target);return j,dur,True
def score(prior,edges,pk):
    histories=[];census=[]
    for j in range(165):
        q=info(j);assert q['design']==pk and q['prior']==str(prior)
        for side,z in zip([1,-1],(q['post'][0],q['post'][-1])):
            census.append(dict(index=j,direction=side,stored=len(z['control']),derivations=z['nodes'],
                x=z['x'],y=z['y'],dual=len(q['post'])==2,sha=sha(path(j))))
            for env,r in z['results'].items():
                for i,(v,n) in enumerate(r['steps']):
                    histories.append(dict(index=j,direction=side,mode=env,trial=i+1,score=v,den=n,rate=v/n))
    for side,edge in zip((1,-1),reversed(edges)):
        assert tuple(sum(x[k] for x in census if x['direction']==side) for k in ['x','y'])==edge
    dump(CENTER/'census.csv',census)
    dump(CENTER/'forward.csv',histories)
    a=pd.DataFrame(histories)
    df=a.groupby(['direction','mode','trial'],as_index=False).rate.mean()
    df.to_csv(CENTER/'summary.csv',index=False)
    print(df.groupby(['direction','mode']).rate.mean().to_string(),flush=True)
def run():
    t=perf_counter();CENTER.mkdir(exist_ok=True,parents=True)
    p,xy=goal()
    sig=dict(code=sha(Path(__file__)),profile=sha(BASE/'profile_24.csv.gz'),weight=str(p),binary=sha(DIR_TABLE))
    put(CENTER/'design.json',sig);pk=sha(CENTER/'design.json')
    print('optimal slope',p,flush=True)
    jobs=[(j,p,pk) for j in range(165)]
    fresh=0
    with ProcessPoolExecutor(max_workers=int(os.environ.get('APEX_JOBS','4'))) as pool:
        fs=[pool.submit(trial,g) for g in jobs]
        for i,f in enumerate(as_completed(fs)):
            j,dt,z=f.result();fresh+=int(z)
            if i<4 or i%5==4:print('verified',i+1,j,round(dt,2),fresh,round(perf_counter()-t,2),flush=True)
    score(p,xy,pk)
    put(CENTER/'timings.json',dict(seconds=perf_counter()-t,fresh=fresh))
if __name__=='__main__':run()
