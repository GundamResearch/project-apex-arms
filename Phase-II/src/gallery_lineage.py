"""CD3. A path is always one transmitted coordinate's ancestry of one real simulation slot.
Serial time t describes different members of the ancestral path, never one long-lived agent.
"""
from gallery_body import *
from gallery_planet import blob
import descent_panel as panel
from descent_score import read_cd
from founder_flow import trace_one,PER_TAG,SIDES,AGES_CD
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os,threading
SHOW=CD/'cases'
FOLDER=DATA/'cases'
LOCALS=threading.local()
PATCH=['focal.kg_body','focal.learn','focal.retain','focal.carrion','focal.seen','focal.kill','focal.intercept','focal.pursue',
    'focal.fresh','focal.shared','focal.hot','focal.cold','focal.injury','focal.dental','rival.kg_body','rival.learn','rival.carrion',
    'grazer.kg_body','grazer.armor','grazer.vigil','grazer.escape','browser.kg_body','browser.armor','browser.vigil','browser.escape',
    'food.grass','food.woods','food.used_grass','food.used_woods','food.removed','food.edible','food.lost']
OBSERVATION=['seen','large','indirect','pursue','intercept','kill','kg','work','injury','dental','matched','fresh','shared','fitness']
TICKS_SHOW=[0,1,8,16,24,32,48,64,80,96,112,132,148,164,180,196,212,228,244,260,264]
class Book:
    def __init__(self):
        self.g=np.empty((265,512,28),'f8')
        self.f=np.empty((265,512,len(OBSERVATION)+2),'f8')
        self.f[-1]=-1.
        self.which=np.array([OBS.index(k) for k in OBSERVATION])
    def __call__(self,s):
        assert s.w==1 and not s.device
        self.g[s.index]=s.pool[:,:64].reshape(-1,28)
        self.f[s.index,:,:-2]=s.report[:,:64].reshape(512,-1)[:,self.which]
        self.f[s.index,:,-2:]=s.encounters[:,:64].reshape(512,-1)[:,[1,8]]
    def complete(self,s):self.g[-1]=s.pool[:,:64].reshape(-1,28)
def select(census):
    totals=census.sum(2).astype('d')
    survives=totals[:,-1]>0
    q=defaultdict(list)
    q[0].append('first')
    for label,mask in [('survives',survives),('loss',~survives)]:
        if mask.any():q[int(np.flatnonzero(mask)[0])].append(label)
    if survives.any():
        x=totals[survives];m=np.median(x,0)
        idx=np.argmin(np.abs(x-m).sum(1))
        q[int(np.flatnonzero(survives)[idx])].append('central')
    return q
def backtrace(books,c,link,gene_table):
    last=int(np.flatnonzero(c.sum(1)>0)[-1])
    ix=np.arange(28)
    here=np.flatnonzero((np.arange(64)<c[last,:,None]).ravel())
    g=books.g[last,here];spans=gene_table[:,2]-gene_table[:,1]
    assert spans.min()>0 and np.isfinite(g).all()
    distances=np.linalg.norm((g-g.mean(0))/spans,axis=1)
    centre=int(here[np.argmin(distances)])
    path=np.zeros((last+1,28),'u2');path[-1]=centre
    for t in range(last-1,-1,-1):
        q=link[t,path[t+1]]
        take=1-((q[:,2]>>ix)&1)
        path[t]=q[ix,take]
    assert np.all(path%64<c[np.arange(last+1)[:,None],path//64])
    assert np.all(path[0]//64<8)
    # A different, forward implementation. Confirm each inherited tag at the endpoint.
    tags=np.broadcast_to(np.arange(512)[:,None],(512,28))
    family={i:{i} for i in np.flatnonzero((np.arange(64)<c[0,:,None]).ravel())}
    for t in range(last):
        live=np.flatnonzero((np.arange(64)<c[t+1,:,None]).ravel())
        e=link[t,live]
        choices=np.unpackbits(e[:,2].copy().view('u1').reshape(-1,4),axis=1,bitorder='little')[:,:28]
        chosen=np.where(choices,e[:,[0]],e[:,[1]])
        new=np.zeros((512,28),'u2')
        new[live]=tags[chosen,ix];tags=new
        family={k:family[v[0]]|family[v[1]] for k,v in zip(live,e)}
    np.testing.assert_array_equal(path[0],tags[centre])
    assert set(path[0])<=family[centre]
    # One row per actual ancestor, including all 28 coordinates held together.
    address=path.astype('i4')+np.arange(last+1)[:,None]*512
    codes,idx=np.unique(address,return_inverse=True)
    step=codes//512;slot=codes%512
    assert len(codes)<65536
    gkey=books.g[step,slot];physical=books.f[step,slot]
    assert np.isfinite(gkey).all() and np.isfinite(physical).all()
    nodes=np.c_[step,slot]
    repro=np.zeros((len(nodes),3),'u4')
    mask=step>0
    repro[mask]=link[step[mask]-1,slot[mask]]
    return dict(nodes=nodes.astype('u2'),path=idx.reshape(path.shape).astype('u2'),source=repro,
                genome=gkey,activity=physical),dict(last=last,survives=last==264,slot=centre,
           founders=sorted(map(int,family[centre])),sources=path[0].tolist(),n=int(len(here)),
           distance=float(distances.min()),nodes=len(nodes))
def migration(c,link,sim):
    move=np.zeros((264,8,8),'u1')
    for t in range(264):
        live=np.arange(64)<c[t+1,:,None]
        orig=link[t,:,0].reshape(8,64)[live]//64
        dest=np.nonzero(live)[0]
        mat=np.bincount(orig*8+dest,minlength=64).reshape(8,8)
        assert np.max(mat)<=64
        assert (sim.road[t,0][mat>0]>0).all()
        move[t]=mat
    np.testing.assert_array_equal(move.sum(1),c[1:])
    return move
def run_case(label,i):
    ctl=panel.design_cd('stress')['settings'][label];h=ctl['h']
    if not hasattr(LOCALS,'s'):LOCALS.s=Descendants(False)
    sim=LOCALS.s;book=Book()
    b,x,m=ancestry_run(sim,h,1,i,ctl['p'],ctl['a'],True,book)
    book.complete(sim)
    n=x['terminal'][0]
    c,link=b['c'][0],b['link'][0]
    assert not np.any((c>64))
    entity,detail=backtrace(book,c,link,sim.recipe[0,0])
    move=migration(c,link,sim)
    sample=np.asarray(list(range(265)),'i4')
    flow,loci=trace_one(**{k:v[0] for k,v in b.items()},seed=m['seed'],times=sample)
    g=entity['genome']
    card,mult,err=frame(g,sim)
    # Head, mass and all coordinates belong to the same animal.
    weight=sim.history[:,0,:,0]
    patch=x['snapshot'][:,0]
    sh=np.stack([patch[...,FIELDS[k+'.n']] for k in GUILDS],-1)
    census=np.concatenate([sh,n[None]]).astype('u1')
    np.testing.assert_array_equal(census[:,:,0],c)
    np.testing.assert_array_equal(patch[1:,:,FIELDS['focal.arrival']],move[:-1].sum(1)-np.diagonal(move[:-1],axis1=1,axis2=2))
    np.testing.assert_array_equal(card[:,26].astype(int),card[:,26])
    assert card.shape[0]==len(entity['nodes'])
    full=np.vstack((weight,x['end']))
    if detail['last']<264:full[264]=0.
    vals=dict(**entity,body=card,mult=mult,census=census,flow=move,demography=flow,origins=loci,link=link,
         community=patch,account=x['receipts'][:,0],market=x['transfer'][:,0],cohort=full,recipe=sim.recipe[0])
    metadata=dict(label=label,key=i,configuration=ctl,seed=m['seed'],subject=detail,numerical=err,run=m)
    return vals,metadata
def mode_key(label,i):return label+'_'+format(i,'03d')
def build_case(pair):
    label,i=pair;id=mode_key(label,i)
    path=SHOW/(id+'.npz')
    if path.exists() and path.with_suffix('.json').exists():
        m=get(path.with_suffix('.json'));assert m['sha']==sha(path)
    else:
        data,m=run_case(label,i)
        m['id']=id
        checkpointer(path,m,data)
    return m
def output_script(m,labels,review):
    id=m['id'];path=SHOW/(id+'.npz')
    with np.load(path) as z:
        a=z['community']
        web={key:blob(z[key].astype(dt)) for key,dt in [('nodes','<u2'),('path','<u2'),('source','<u4'),
            ('genome','<f4'),('activity','<f4'),('body','<f4'),('mult','<f4'),('census','u1'),('flow','u1'),
            ('demography','<f4'),('cohort','<f4'),('account','<f4')]}
        web.update(regional=blob(a[:,:,[FIELDS[key] for key in PATCH]].astype('<f4')),
                    exchange=blob(z['market'][:,:,0,:].astype('<f4')))
        xp=z['census'];j=m['key'];s=m['subject'];u=z['body'][-1]
        np.testing.assert_array_equal(xp[:,:,0],review['census'][j])
        np.testing.assert_array_equal(xp[-1],review['terminal'][j])
        np.testing.assert_allclose(z['demography'][AGES_CD],review['summary'][j],atol=1.e-12)
        np.testing.assert_allclose(z['origins'][AGES_CD],review['by_coordinate'][j],atol=1.e-12)
        np.testing.assert_allclose(z['account'].sum(0),review['receipts'][j],atol=1.e-12)
        np.testing.assert_allclose(z['market'].sum(1).sum(0),review['market'][j],atol=1.e-12)
        index=dict(id=id,tags=labels,key=j,seed=m['seed'],label=m['label'],subject=s,record=m['sha'],
            end=xp[-1].sum(0).tolist(),origin=xp[0].sum(0).tolist(),peak=int(xp[:,:,0].sum(1).max()),
            locators=np.unique(z['nodes'][:,1]//64).tolist())
        signals=dict(zip(CARD_FIELDS,u))
        values=dict(case=id,key=j,seed=m['seed'],condition=m['label'],tags=' '.join(labels),persists=s['survives'],
            t=s['last'],deme=KEYS[s['slot']//64],slot=s['slot']%64,represented=len(set(s['sources'])),
            reachable=len(s['founders']),max_numeric_error=m['numerical'])|signals
    update=save_js(FOLDER/(id+'.js'),"APX_RUNS['"+id+"']",web)
    return index,values,update
def generate(jobs=4,first=False,subset=None):
    SHOW.mkdir(exist_ok=True,parents=True);FOLDER.mkdir(exist_ok=True,parents=True)
    design=panel.design_cd('stress')
    used=subset or design['labels']
    t0=perf_counter()
    if first:
        a=Descendants(False)
        with ThreadPoolExecutor(jobs) as pool:
            for q in pool.map(build_case,[(k,0) for k in used]):
                print(q['id'],q['subject']['last'],q['subject']['nodes'],q['numerical'],flush=True)
        return
    cfg={};manifest=[];values=[];catalog={};entities=0;run_count=0
    with ThreadPoolExecutor(jobs) as pool:
        for name in used:
            review,meta=read_cd('stress',name)
            chosen=select(review['census'])
            keys=list(chosen)
            data=[]
            for m in pool.map(build_case,[(name,i) for i in keys]):
                record,card,output=output_script(m,chosen[m['key']],review)
                data.append(record);manifest.append(output);values.append(card)
                entities+=m['subject']['nodes'];run_count+=1
            pop=review['census']
            burden=pop.sum((1,2));hist=pop.sum(2)
            v=design['settings'][name]
            catalog[name]=dict(name=name,forcing=v['h']['force'],mode=v['h']['mode'],guild=v['h']['guild'],
                conditions=v['h'],policy=v['p'],access=v['a'],n=len(pop),present=int((hist[:,-1]>0).sum()),records=data,
                # Includes all extinctions with zero and all recruitment censuses.
                quantiles=np.quantile(hist,[.1,.5,.9],axis=0).round(2).tolist(),sum=hist.sum(0).tolist(),
                regions=blob(pop.mean(0).astype('<f4')),alive=(hist>0).sum(0).tolist(),
                terminals=(review['terminal'].sum(1)>0).sum(0).tolist())
            print(name,keys,catalog[name]['present'],round(perf_counter()-t0,1),flush=True)
    spec=dict(runs=catalog,tagFields=GENE_NAMES,cardFields=CARD_FIELDS,accountFields=LOG_FIELDS,marketFields=MARKET,
        demoFields=SIDES,patchFields=PATCH,regions=list(KEYS),generations=264,
        observed=OBSERVATION+['challenges','held'],engine='CD3',recipe=get(SHOW/'reference_000.json')['configuration'])
    js=save_js(DATA/'archive.js','APX_ARCHIVE',spec)
    pd.DataFrame(values).to_csv(SHOW/'subjects.csv',index=False)
    info=dict(runs=run_count,nodes=entities,seconds=perf_counter()-t0,largest_error=max(v['max_numeric_error'] for v in values),
              payload=sum(r['bytes'] for r in manifest),manifest=js)
    put(SHOW/'catalog.json',dict(audit=info,items=manifest,summaries=SIDES,by_coordinate=PER_TAG,genes=GENE_NAMES,
            counters=GUILDS,regions=list(KEYS),patch=ALL,account=LOG_FIELDS,market=MARKET,card=CARD_FIELDS,
            activity=OBSERVATION+['challenges','held']))
    print(info,flush=True)
if __name__=='__main__':generate(int(os.environ.get('APEX_JOBS',4)),len(sys.argv)>1 and sys.argv[1]=='first')
