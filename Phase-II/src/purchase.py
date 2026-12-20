"""BG2. Separate possession, use and disuse with a matched mechanical knockout."""
from assay import *
from itertools import product
from volume import CONFIG
LOC=ECO/'purchase'
PANEL=LOC/'screens'
SEED=108023395
D=256;BATCH=8;PER=4096
# name,family,body ratio,head ratio,L,A,R,G
MOVES=[
 ('root','root',1.,1.,1.,1.,1.,1.),
 ('short','root',1.,1.,.70,1.,1.,1.),
 ('short_lean','root',1.,1.,.70,.62,.8,.78),
 ('long25','root',1.,1.,1.25,1.,1.,1.),
 ('long50','root',1.,1.,1.5,1.,1.,1.),
 ('long75','root',1.,1.,1.75,1.,1.,1.),
 ('mobile','root',1.,1.,1.,1.,1.4,1.),
 ('power','root',1.,1.,1.,1.55,1.,1.45),
 ('both25','root',1.,1.,1.25,1.3,1.22,1.2),
 ('both50','root',1.,1.,1.50,1.6,1.34,1.38),
 ('both75','root',1.,1.,1.75,2.,1.45,1.52),
 ('small','small',.5,1.,1.,1.,1.,1.),
 ('small50','small',.5,1.,1.5,1.,1.,1.),
 ('smallstrong','small',.5,1.,1.5,1.60,1.34,1.38),
 ('slim','slim',1.,.85,1.,1.,1.,1.),
 ('slim50','slim',1.,.85,1.5,1.,1.,1.),
 ('slimstrong','slim',1.,.85,1.5,1.60,1.34,1.38),
 ('flex','root',1.,1.,1.5,1.,1.40,1.)]
def environment():
    rows=[]
    for i,u in enumerate(qmc.Sobol(21,seed=SEED).random_base2(8)):
        a=H0.copy();b=H1.copy()
        a[0]=np.log(.40+1.6*u[0]);b[0]=np.log(1.9+7.5*u[1])
        a[1:4]=[.05,.20,.18]+u[2:5]*[.57,.52,.64]
        b[1:4]=[.11,.15,.16]+u[5:8]*[.69,.55,.58]
        region=int(u[8]*8);q=int(264*u[9]);e=scene()[q,region]
        p=pars(pressure=np.exp(np.log(.40)+np.log(4.)*u[10]),oppose=.5+1.15*u[11],
            armcost=np.exp(np.log(.15)+np.log(16.)*u[12]),armrisk=np.exp(np.log(.10)+np.log(32.)*u[13]),
            stiffness=.20+1.6*u[14],gap=1.33+u[15],fmr=u[16],days=1.8+1.4*u[17],
            predictable=u[18],crouch=.44*u[19],shell=.7+.70*u[20],social=0.)
        rows.append((a,b,e,p,q,region))
    return rows
def body(i):
    g=G0.copy()
    g[[0,1,3,4,5,6]]=np.log(MOVES[i][2:])
    return g
def panel(env,start):
    rows=[]
    for i in range(start,start+8):
        a,b,e,p,_,_=env[i]
        for j in range(BATCH):
            seed=SEED*100000+i*100+j
            for variant in range(len(MOVES)):
                g=body(variant)
                for on in [1.,0.]:
                    v=p.copy();v[PARAM.index('contact')]=on
                    rows.append(scenario(g,a,b,e,v,seed))
    return rows
def part(assay,env,start,log):
    f=PANEL/f'{assay.case}_{start:03d}.npz';meta=f.with_suffix('.json')
    if f.exists() and meta.exists():assert sha(f)==get(meta)['sha'];return
    log.active='rows'
    rows=panel(env,start)
    log.active=f.stem;sync();a=perf_counter()
    z=[]
    for i in range(0,len(rows),288):z.append(assay.trial(rows[i:i+288],PER,aggregate=True)[0])
    sync();t=perf_counter()-a;log.active='write'
    y=np.concatenate(z).reshape(8,BATCH,len(MOVES),2,len(STATS))
    assert np.isfinite(y).all() and np.max(y[:,:,:,1,12:13])==0.
    with f.with_suffix('.tmp').open('wb') as w:np.savez_compressed(w,values=y)
    f.with_suffix('.tmp').replace(f)
    put(meta,dict(sha=sha(f),case=assay.case,first=start,trials=len(rows)*PER,steps=len(rows)*PER*assay.turns,seconds=t))
    print(assay.case,start,round(t,3),flush=True)
def run():
    PANEL.mkdir(parents=True,exist_ok=True);env=environment()
    pd.DataFrame(MOVES,columns=['variant','reference','mass_ratio','head_ratio','arm_length','arm_area','ROM','grip']).to_csv(LOC/'panel.csv',index=False)
    dump(LOC/'settings.csv',[dict(s=i,step=q,region=KEYS[r],**dict(zip(COLUMNS,e)),**dict(zip(PARAM,p)),
        **{'small_'+k:x for k,x in zip(HG,a)},**{'large_'+k:x for k,x in zip(HG,c)}) for i,(a,c,e,p,q,r) in enumerate(env)])
    with Meter(.5) as log:
        for case in CONFIG:
            model0=Assay(case,24,False)
            for i in range(0,D,8):
                part(model0,env,i,log)
                if log.records:dump(LOC/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del model0
    put(LOC/'hardware.json',dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()