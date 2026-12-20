"""BQ1. Mean-preserving mutation stress in the transmission simulator."""
from transmission import *
from regional import *
import json
BQ=BH/'variation'
NKEY=128
SEED1=841001271
def rewrite(txt):
    # C_EARLY is an unused parameter, zero by original definition. Name it here only.
    assert txt.count('C_EARLY')==1
    protect='''INLINE R restricted(R x, R shock, R sigma, R lo,R hi,R law,int kind,int index){
     int adapt=(law>1.5 || (law>.5 && kind<2 && (index==19||index==20||index==24)));
     if(!adapt)return reflect(x+sigma*shock,lo,hi);
     if(sigma==0.)return x;
     R d=low(x-lo,hi-x);
     return x+sigma*shock*low(1.,d/(2.5*sigma));
}
'''
    def one(a,b):
        nonlocal txt
        if txt.count(a)!=1:raise KeyError((a,txt.count(a)))
        txt=txt.replace(a,b)
    # Preserve the original multiplication order on the founding random numbers.
    one('ENTRY void start_life(',protect+'ENTRY void start_life(')
    one('if(b[3]>r(0.))x=reflect(x+words_at(a,l)*b[3]*breadth,b[1],b[2]);',
        '''if(b[3]>0.){
           if(config[w*NP+C_EARLY]==0.)x=reflect(x+words_at(a,l)*b[3]*breadth,b[1],b[2]);
           else x=restricted(x,words_at(a,l),b[3]*breadth,b[1],b[2],config[w*NP+C_EARLY],k,j+l);
        }''')
    one('if(v[3]>r(0.))x=reflect(x+p[C_MUT]*v[3]*words_at(b,r0),v[1],v[2]);',
        '''if(v[3]>0.)x=restricted(x,words_at(b,r0),p[C_MUT]*v[3],v[1],v[2],p[C_EARLY],k,a0);''')
    return txt
@lru_cache(maxsize=16)
def kernels(t,c,d,device,vector):
    code=rewrite(add_record(program(('assay.h','arena.h','ledger.h','snapshot.h','transmit.h'),False,t,c,d)))
    names=KERNELS+['allele_probability','transmission']
    if device:return dict(zip(names,gpu(code,names)))
    lib=cpu(code,vector)
    out={k:getattr(lib,k) for k in names}
    for key in out:out[key].restype=None
    return out
class Mutation(Tracer):
    def __init__(self,turns=24,cap=64,case='trunk',cells=KEYS,device=True,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernels(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
def options():
    return dict(correct={},off=dict(learning=0.),shuffle=dict(fake=1.),free=dict(mindcost=0.),innate={},
        half=dict(mindcost=.5),alone=dict(social=0.),x2=dict(mindcost=2.),quarter=dict(mindcost=.25),
        free_alone=dict(social=0.,mindcost=0.),drift={})
STUDIES={'standard':{},'low':dict(gain=.08),'high':dict(gain=.72),'slow':dict(sd=.40),
 'linked':dict(link=1.),'small':dict(cap=32),'large':dict(cap=128),'rapid':dict(clock=2),'slowstep':dict(clock=2,sd=2**-.5),
 'long':dict(turns=48,herd=40.),'short':dict(turns=12,herd=10.),'market':dict(market=False),'moderate':dict(food='usual')}
def grid():
    for regime,herb in product(['stable','flip','wind'],['fixed','full']):
        j=2*['stable','flip','wind'].index(regime)+int(herb=='full')
        for label,base in STUDIES.items():
            if regime!='stable' and label not in ('standard','long'):continue
            if label=='standard':policies=['correct','off','shuffle','free','innate','half','alone','x2','quarter','drift']
            elif label in ('rapid','slowstep','large','small','long','short','market','moderate'):policies=['correct','innate','shuffle']
            else:policies=['correct','off']
            for law in (['fold','mind','every'] if label=='standard' else ['fold','mind']):
                for k in policies:
                    yield dict(block=j,regime=regime,food='thin',herb=herb,case=label,law=law,policy=k,sd=1.,
                    link=0.,gain=.24,cap=64,clock=1,turns=24,herd=20.,market=True)|base
def specs(h,rep,offset=0):
    g=G0.copy();g[19]=h['gain']
    p=FOOD[h['food']]|INFO[h['regime']]|dict(account=1.,early=float(['fold','mind','every'].index(h['law'])),
            linkage=h['link'],mut=h['sd'],herd=h['herd'],neutral=float(h['policy']=='drift'),scav=float(h['market']))
    variant=(['innate'] if h['policy']=='innate' else [])+(['noscan'] if not h['market'] else [])
    seed=SEED1+100000*h['block']+offset
    return [spec(seed=seed+j,prey=h['herb']=='full',controls=p,founder=tuple(g),variant='+'.join(variant or ['default'])) for j in range(rep)]
def configure(s,hs,n,offset=0):
    w=[a for h in hs for a in specs(h,n,offset)]
    configured(s,w,hs[0]['clock'])
    # Change only the focal controller, endogenous responses of competitors remain free.
    for j,h in enumerate(hs):
        for k,v in options()[h['policy']].items():s.params[s.w+j*n:s.w+(j+1)*n,PARAM.index(k)]=v
    return w
def walls(s,res):
    g=res['genes'][:,:,:s.cap,:]
    mask=np.arange(s.cap)<res['terminal'][:,:,0,None]
    x=g[:,:,:,[19,20,24]]
    assert np.all((x>=0)&(x<=1))
    values=[np.sum(mask[...,None]&b,(1,2)) for b in [x==0,x==1,x<.01,x>.99]]
    return np.stack(values,axis=2).astype('u2')
def sample(s,rows,n):
    t=perf_counter();w=configure(s,rows,n)
    h=rows[0];q=h['clock'];points=[0,16*q-1,80*q-1,176*q-1,264*q-1]
    res=s.run(points,keep=True,visit=(v:=Endpoints(s)))
    gpu_s=perf_counter()-t
    path,check=summarize(s,res,CUTS*q)
    qc=res['qc']
    out=trim(s,res,[FIELDS[k] for k in TRAJECTORY],())|path|dict(derived=v.out,walls=walls(s,res))
    assert np.array_equal(res['terminal'][:,:,0].sum(1)>0,path['duration'].sum(1)==264*q)
    rec=dict(start_keys=[x.seed for x in w[::n]],rep=n,n=len(w),turns=s.turns,capacity=s.cap,steps=s.steps,
        max_err=qc[...,7:12].max((0,1,2)).tolist(),breeders=qc[...,:4].sum((0,1,2)).tolist(),
        path_check=check,gpu_s=gpu_s,elapsed=perf_counter()-t)
    return out,rec
def run():
    BQ.mkdir(parents=True,exist_ok=True)
    tick=[0,15,79,175,263]
    h=list(grid());order=defaultdict(list)
    for i,r in enumerate(h):order[r['turns'],r['cap'],r['clock']].append(i)
    plan=dict(rep=NKEY,ticks=tick,cells=[dict(cell=i,label=r) for i,r in enumerate(h)],history=TRAJECTORY,columns=ALL,
              regions=KEYS,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES,fate=FATES,bounds=EDGES,
              walls=['zero','one','below01','above99'],wallgenes=['learn','retain','social'])
    file=BQ/'plan.json'
    if file.exists():assert get(file)==json.loads(json.dumps(plan))
    else:put(file,plan)
    design=sha(file)
    t=perf_counter();total=0;ix=0
    with Meter(.8) as meter,ThreadPoolExecutor(1) as pool:
        work=None
        for (turns,c,clock),group in order.items():
            width=max(1,int(384*64/c/NKEY))
            s=None
            for i in range(0,len(group),width):
                part=group[i:i+width];total+=len(part)
                f=BQ/f'p{ix:04d}.npz';ix+=1
                m=f.with_suffix('.json')
                if f.is_file() and m.is_file():
                    b=get(m);assert b['sha']==sha(f) and b['design']==design and b['cells']==part
                    continue
                meter.active=f.stem
                if s is None:s=Mutation(turns,c)
                out,b=sample(s,[h[j] for j in part],NKEY)
                b.update(cells=part,design=design)
                if work:work.result()
                work=pool.submit(checkpointer,f,b,out)
                if ix%4==1 or total==len(h):
                    print(total,len(h),turns,c,clock,round(b['elapsed'],2),round(perf_counter()-t,1),flush=True)
                    if meter.records:dump(BQ/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
            if s is not None:del s
        if work:work.result()
    put(BQ/('device_'+meter.stamp.replace(':','-')+'.json'),dict(stats=meter.stats(),model=model()))
if __name__=='__main__':run()
