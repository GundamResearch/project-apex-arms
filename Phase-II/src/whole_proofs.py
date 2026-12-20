"""Verify and replay a complete cover of continuous angle boxes, whole hands only."""
from whole_hand import *
import sys
def setup():
    for r,stop,g in product(['1','1.25','1.35','1.5','1.7'],['5',None],[17,18,22,32]):
        for d in [-20,0,10,20,30,40,50,60,80,100]:
            yield dict(range0=r,stop=stop,gap=g,transfer=d,additional=0,fraction=None)
        for e,k in product([20,50,100],['0',None,'1']):
            yield dict(range0=r,stop=stop,gap=g,transfer=0,additional=e,fraction=k)
def corner(config,pick=None):
    p,q,u=link_vectors(**{k:v for k,v in config.items() if k not in ('stop','range0')})
    wrist,tip,O,known=coordinate()
    x=bounds('basis',config['range0']);v=config['stop']
    h=[rad(x[0][0]),rad(0),rad(v if v is not None else x[2][1])]
    b1=rot(u[0],-h[0])((A(0),A(1),A(0)))
    b2=rot(u[1],-h[1])(b1);b3=rot(u[2],-h[2])(b2)
    pts=raw_integer('RightHand')-known
    if pick is None:pick=int(np.argmax(pts@np.array([float(v.mid()) for v in b3])))
    delta=add(raw_point(pts[pick]),mul(-1,tip))
    upper=-(O[1]+dot(p,b1)+dot(q,b2)+dot(delta,b3))
    return pick,upper
def one(cfg):
    pick,ub=corner(cfg)
    guess=float(ub.mid())
    upper=format(guess+1.e-9,'.11f')
    assert val(upper)>ub
    # Candidate offsets tested from tightest first. Only a certified cover is recorded.
    for err in [1.e-6,1.e-5,.0001,.001,.01]:
        lower=format(guess-err,'.11f')
        try:m,d=bound(**cfg,limit=lower,maximum=12000)
        except ArithmeticError:continue
        return cfg|dict(upper=upper,lower=lower,vertex=pick)|m,d
    raise ArithmeticError(cfg)
def replay():
    f=PROOF/'whole.dat';meta=get(PROOF/'cover.json')
    assert meta['sha']==sha(f)
    v=zlib.decompress(f.read_bytes());n=0
    for cfg,j in zip(setup(),meta['records'],strict=True):
        assert {k:j[k] for k in cfg}==cfg
        pick,ub=corner(cfg,j['vertex'])
        assert ub<val(j['upper']) and ub>val(j['lower'])
        tape=v[n:n+j['nodes']]
        m,d=bound(**cfg,limit=j['lower'],cuts=tape)
        assert m['nodes']==j['nodes'] and d==tape
        n+=len(tape)
    assert n==len(v)
    assert get(PROOF/'crossing.json')==crossing()
    print('verified',len(meta['records']),n,flush=True)
def make_table(rows):
    tab=[]
    for v in rows:
        low=val(v['lower']);high=val(v['upper'])
        assert high-low>0
        for kg in (60,80,100,120):
            b=radius(kg)
            tab.append(v|dict(spacer_mm=v['gap'],kg=kg,half_width=float(b.mid()),gap=float((low-b).mid()),rejected=bool(low>b),
              gap_10mm=bool(low>b+val('.01')),gap_15mm=bool(low>b+val('.015'))))
    df=pd.DataFrame(tab)
    df.to_csv(PROOF/'radii.csv',index=False)
    return df
def panel():
    PROOF.mkdir(exist_ok=True,parents=True)
    put(PROOF/'crossing.json',crossing())
    t=perf_counter();tree=bytearray();rows=[]
    for i,c in enumerate(setup()):
        row,d=one(c);rows.append(row);tree+=d
        if i%60==59:print(i+1,len(tree),round(perf_counter()-t,2),flush=True)
    f=PROOF/'whole.dat';f.write_bytes(zlib.compress(bytes(tree),9))
    put(PROOF/'cover.json',dict(sha=sha(f),nodes=len(tree),bits=ctx.prec,integer_scale=U0,normal_scale=U1,
         vertices=len(digit()),records=rows,seconds=perf_counter()-t))
    df=make_table(rows)
    print('proofs',len(rows),len(tree),flush=True)
    print(df.query("gap_10mm and range0=='1.5' and transfer==0 and additional==0 and gap_15mm==False")[['range0','stop','lower','upper','kg','gap']].round(5).to_string(index=False))
    replay()
if __name__=='__main__':
    if 'verify' in sys.argv:replay()
    else:panel()