"""BW5b. Continuous width exclusion for an entire interval of shaft exchanges.

For every triple of joint angles and every fixed material hand point,
the lateral coordinate is affine in the redistribution d and spacer g.
The minimum of affine functions is concave. Lower bounds on the four
corners thus give a lower bound throughout each rectangle, by interpolation.
The SAME material point and angles give a feasible upper at each corner
for the unconstrained lateral envelope only. Neither collisions nor forces
are required for this exclusion. Only the wrist-barrier case uses a collision.
"""
from whole_proofs import *
from itertools import product
AP=BW/'boundary'/'aperture'
LEFT=-90;RIGHT=180
STOPS=['4.13',None]
RANGE=['1','1.1','1.2','1.25','1.30','1.35','1.40','1.45','1.5','1.55','1.60','1.65','1.7','1.75','1.80','1.85','1.90','1.95','2']
GAP=[17,32]
def configs():
    for r,stop,g,x in product(RANGE,STOPS,GAP,[LEFT,RIGHT]):
        yield dict(range0=r,stop=stop,gap=g,transfer=x,additional=0,fraction=None)
def outer(c,g,key):
    v=val(g)
    a=val(c[17][key]);b=val(c[32][key])
    return a+(b-a)*(v-17)/15
def intercept(v,t):
    a=v[LEFT];b=v[RIGHT]
    assert a>b
    return LEFT+(RIGHT-LEFT)*(a-t)/(a-b)
def show(bounds):
    rows=[]
    for r,s in product(RANGE,STOPS):
        subset=[a for a in bounds if a['range0']==r and a['stop']==s]
        assert len({k['vertex'] for k in subset})==1
        for g in (17,18,22,32):
            raw={x:{a['gap']:a for a in subset if a['transfer']==x} for x in (LEFT,RIGHT)}
            uv={k:{x:outer(raw[x],g,k) for x in raw} for k in ['lower','upper']}
            for m,tis in product([40,60,80,100,120],[0,5,10,15,25]):
                target=radius(m)+val(tis)/1000
                l,h=[intercept(uv[k],target) for k in ['lower','upper']]
                assert h>l
                if l<LEFT or h>RIGHT:continue
                assert h-l<val('.002')
                def display(x,mul=1000000):
                    return [int((x*mul).lower().floor().unique_fmpz())/mul,int((x*mul).upper().ceil().unique_fmpz())/mul]
                lower=display(l)[0];upper=display(h)[1]
                assert val(lower)<l and val(upper)>h
                rows.append(dict(range0=r,wrist=s or 'open',spacer_mm=g,kg=m,tissue_mm=tis,rejected_below=lower,
                     relaxed_by=upper,width=upper-lower,vertex=subset[0]['vertex']))
    df=pd.DataFrame(rows)
    df.to_csv(AP/'thresholds.csv',index=False)
    print(df.query("range0=='1.5' and tissue_mm==0 and kg in (60,80)").to_string(index=False),flush=True)
def build():
    t=perf_counter()
    AP.mkdir(exist_ok=True,parents=True)
    put(AP/'wall.json',crossing('4.13',12761,235))
    tape=bytearray();rows=[]
    for i,c in enumerate(configs()):
        row,y=one(c);rows.append(row);tape.extend(y)
        if i%20==19:print(i+1,len(tape),round(perf_counter()-t,2),flush=True)
    f=AP/'cells.dat'
    f.write_bytes(zlib.compress(tape,9))
    put(AP/'record.json',dict(sha=sha(f),nodes=len(tape),bits=ctx.prec,rows=rows,seconds=perf_counter()-t))
    show(rows)
def verify():
    assert get(AP/'wall.json')==crossing('4.13',12761,235)
    record=get(AP/'record.json')
    f=AP/'cells.dat';assert sha(f)==record['sha']
    trace=zlib.decompress(f.read_bytes())
    n=0
    for c,a in zip(configs(),record['rows'],strict=True):
        assert all(a[k]==c[k] for k in c)
        _,ub=corner(c,a['vertex'])
        assert val(a['upper'])>ub>val(a['lower'])
        v=trace[n:n+a['nodes']]
        score,tape=bound(**c,limit=a['lower'],cuts=v)
        assert score['nodes']==a['nodes'] and tape==v
        n+=len(tape)
    assert n==len(trace)
    print('verified',n)
if __name__=='__main__':
    if 'verify' not in sys.argv:build()
    verify()
