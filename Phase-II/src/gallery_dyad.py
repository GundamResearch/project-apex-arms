"""CG. Archive three dyads' full decision sets for each exhibited run.
All alternative decisions are conditional on exactly the original external opportunities.
"""
from gallery_lineage import *
from interference import cc_text
import os,contextlib,json
from time import perf_counter
from gallery_planet import WEB
from concurrent.futures import ThreadPoolExecutor
CG=CD/'decisions'
PROF='present slot kg gain retention prefer persist detour social carrion neural delay daily demand learning observe days predictability woody rough low high focal rival visual scent learn_cost'.split()
OPTIONS='visible choose_z route_z chase_z coin_prey coin_route coin_go guess best walk kg defense vigil escape index work injury tooth food intercept secure force load stage value index_q challenge reach capable held protected lost offer MPa stress'.split()
OUT='stage prey route micro work injury tooth food value arm challenge held read q0 q1 q2 q3 after0 after1 after2 after3'.split()
assert (len(PROF),len(OPTIONS),len(OUT))==(27,35,21)
POLICY=np.array([[1.,1.,1.],[0.,1.,1.],[1.,1.,0.],[1.,0.,1.],[.5,.5,.5],[.73,.31,.49],[.35,.8,0.]],'d')
def source_cg():
    src=cc_text()
    orig=src[src.index('INLINE Trial act('):src.index('INLINE Update reward(')]
    def edit(a,b):
        nonlocal orig
        assert orig.count(a)==1,a
        orig=orig.replace(a,b)
    edit('INLINE Trial act(','INLINE Trial potential(')
    edit('R avail1){','R avail1,int forced,R *record){')
    edit('if(w.visible0+w.visible1==r(0.))return w;','if((forced<2?w.visible0:w.visible1)==r(0.))return w;')
    edit('int j=w.visible0==r(0.)?1:(w.visible1>r(0.)&&uniform(find.c)<sigmoid(choice));','int j=forced/2;')
    edit('int route=(uniform(find.d)<sigmoid(tactic));','int route=forced%2;')
    edit('if(uniform(sight.c)>=sigmoid(go))return w;', '''record[0]=1.;record[1]=choice;record[2]=tactic;record[3]=go;
     record[4]=uniform(find.c);record[5]=uniform(find.d);record[6]=uniform(sight.c);
     record[7]=guess;record[8]=best;record[9]=w.work;''')
    top=f'\n#define NPROF {len(PROF)}\n#define NOPTION {len(OPTIONS)}\n#define NOUT {len(OUT)}\n'
    return src+top+orig+'\n'+(ROOT/'src/gallery_dyad.h').read_text(encoding='utf8')
@lru_cache(maxsize=1)
def c_kernel():
    lib=cpu(source_cg(),True);k=lib.trace_pair;k.restype=None
    return k
def dyad(s,row):
    assert s.w==1 and not s.device
    code=int(row['slot'])
    i,j=divmod(code,64);t=s.index
    assert t==row['census'] and s.pop.reshape(-1,4)[i,0]>j
    actor=s.pool[i,j]
    np.testing.assert_array_equal(actor,row['reference'])
    s.kernels['trace_pair']=c_kernel()
    info=np.zeros((2,len(PROF)),'d');table=np.zeros((2,24,4,len(OPTIONS)),'d')
    trace=np.zeros((len(POLICY),2,24,len(OUT)),'d')
    pool=s.pool
    if s.policy=='silent':
        pool=pool.copy();pool[:,:64,[19,20,24]]=0.
    s.call('trace_pair',1,pool,s.pop,s.seeds,s.env[t],s.params,*s.base_geo,*s.hand_data,s.settings,
        i,j,t,len(POLICY),POLICY,info,table,trace)
    assert np.isfinite(info).all() and np.isfinite(table).all() and np.isfinite(trace).all()
    assert info[0,0]==1. and info[1,0]==int(s.pop.reshape(-1,4)[i,0]>(j^1))
    row['report']=np.zeros((2,len(OBS)))
    for q in range(int(info[:,0].sum())):
        who=j^q
        a=trace[0,q];report=s.report[i,who]
        day=a[:,0]
        natural=np.r_[(day>0).sum(),(a[:,1]==1).sum(),(a[:,2]==1).sum(),(day>=2).sum(),
          (day>=3).sum(),(day==4).sum(),a[:,7].sum(),a[:,4].sum(),a[:,5].sum(),a[:,6].sum()]
        np.testing.assert_allclose(natural,report[:10],rtol=1.e-11,atol=1.e-10)
        np.testing.assert_array_equal(a[:,10:12].sum(0),s.encounters[i,who,[1,8]])
        np.testing.assert_allclose(info[q,[2,10,12]],report[[34,33,24]],atol=1.e-10)
        np.testing.assert_allclose((a[:,0]>0).astype(float),table[q,:,:,0].max(-1))
        np.testing.assert_array_equal(table[q,:,0,0],table[q,:,1,0])
        np.testing.assert_array_equal(table[q,:,2,0],table[q,:,3,0])
        assert np.array_equal(table[q,:,:,0]>0,table[q,:,:,23]>=2.)
        row['report'][q]=report.copy()
    raw=np.r_[row['report'][0,[OBS.index(k) for k in OBSERVATION]],trace[0,0,:,10:12].sum(0)]
    np.testing.assert_allclose(raw,row['match'],rtol=1.e-11,atol=1.e-10)
    row.update(profile=info,potential=table,expected=trace)
THREAD_CG=threading.local()
def prepare_cg(id):
    if not hasattr(THREAD_CG,'s'):THREAD_CG.s=Descendants(False)
    sim=THREAD_CG.s
    f=SHOW/(id+'.npz');meta=get(f.with_suffix('.json'))
    assert meta['sha']==sha(f)
    d=meta['configuration'];h=d['h'];last=meta['subject']['last']
    stop=min(263,last)
    with np.load(f) as z:
        rows=[]
        for t in [0,stop//2,stop]:
            k=int(z['path'][t,19])
            assert z['nodes'][k,0]==t
            rows.append(dict(census=t,slot=int(z['nodes'][k,1]),node=k,reference=z['genome'][k],
                             match=z['activity'][k]))
        link=z['link'];target=z['census'][:,:,0]
    at={row['census']:row for row in rows};assert len(at)==3
    def hook(s):
        if s.index in at:dyad(s,at[s.index])
    logs,x,m=ancestry_run(sim,h,1,meta['key'],d['p'],d['a'],False,hook)
    np.testing.assert_array_equal(logs['c'][0],target)
    np.testing.assert_array_equal(logs['link'][0],link)
    assert m['seed']==meta['seed']
    data={key:np.stack([row[key] for row in rows]) for key in rows[0]}
    label=dict(case=id,seed=meta['seed'],key=meta['key'],policy=d['p'],access=d['a'],reproduction=m,
           checksum=meta['sha'],samples=len(rows))
    return data,label
def store_cg(id):
    f=CG/(id+'.npz');inf=f.with_suffix('.json')
    if not (f.exists() and inf.exists()):
        data,label=prepare_cg(id)
        checkpointer(f,label,data)
    else:
        label=get(inf);assert label['sha']==sha(f)
        with np.load(f) as z:data={k:z[k] for k in z}
    trace=data['expected'];base=trace[:,0,0];off=trace[:,1,0]
    records=[]
    for j in range(3):
        row=dict(case=id,phase=j,slot=int(data['slot'][j]),census=int(data['census'][j]),partner=int(data['profile'][j,1,0]),
            seen=int(np.sum(base[j,:,0]>0)),choice_changes=int(np.sum(np.any(base[j,:,1:3]!=off[j,:,1:3],1))),
            action_changes=int(np.any(base[j,:,:3]!=off[j,:,:3],1).sum()),gain=data['profile'][j,0,3],
            inherited=data['reference'][j,19],daily=data['profile'][j,0,12])
        for k,v in enumerate(trace[j,:,0]):
            tag='_'+str(k)
            row.update({'kill'+tag:int((v[:,0]==4).sum()),'food'+tag:float(v[:,7].sum()),'injury'+tag:float(v[:,5].sum()),
                      'work'+tag:float(v[:,4].sum()),'reward'+tag:float(v[:,8].sum())})
        records.append(row)
    doc=dict(profile=data['profile'].tolist(),census=data['census'].tolist(),slot=data['slot'].tolist(),node=data['node'].tolist(),
      offers=blob(data['potential'].astype('<f8')),policy=label['policy'],id=id)
    file=save_js(DATA/'lives'/(id+'.js'),"APX_LIVES['"+id+"']",doc)
    return records,file
def run_cg():
    t=perf_counter()
    (DATA/'lives').mkdir(exist_ok=True);CG.mkdir(exist_ok=True)
    keys=list(pd.read_csv(SHOW/'subjects.csv').case)
    rows=[];files=[]
    c_kernel()
    with ThreadPoolExecutor(int(os.environ.get('APEX_JOBS',6))) as service:
        for v,f in service.map(store_cg,keys):
            rows+=v;files.append(f)
            print('action',len(files),len(rows),f['name'],round(perf_counter()-t,2),flush=True)
    pd.DataFrame(rows).to_csv(CG/'cases.csv',index=False)
    assert len(rows)==len(keys)*3
    audit=dict(profile=PROF,fields=OPTIONS,steps=24,controls=POLICY.tolist(),output=OUT,
       pairs=len(rows),partners=sum(r['partner'] for r in rows),
       data_size=sum(u['bytes'] for u in files),seconds=perf_counter()-t,files=files)
    put(CG/'audit.json',audit)
    save_js(DATA/'pair.js','APX_TAPE',dict(controls=POLICY.tolist(),slots=2,turns=24,fields=OPTIONS,header=PROF,output=OUT))
    print({k:audit[k] for k in ['pairs','partners','data_size','seconds']})
if __name__=='__main__':run_cg()
