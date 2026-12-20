"""Prospective timing forecasts. Permanent shifts measured separately from pulse histories.
The output is signed, late large-resource phase minus early large-resource phase.
"""
from io_apex import *
from ensembles import *
from native import Native,has_simd
from scipy.special import logit
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import argparse,time
LENGTHS=(25,70,140)
HORIZONS=(0,12,40,80,160,320,600)
AMPLITUDES=(.04,.35,1.,1.5)
STARTS=(100,1600)
POINTS=(.25,.5,.68,.76,.90)
EPSILON=.002
def step_plan(L,H,delta,amp):
    # 6 independent shifts followed by 2 replays per amplitude.
    t=np.arange(2*L+max(H))
    indices=np.array([0,L,2*L])
    x=(t[None,:]>=indices[:,None]).astype(float)
    u=2*x[1]-x[0]-x[2]
    assert np.all(u[:L]==-1.) and np.all(u[L:2*L]==1.) and np.all(u[2*L:]==0.)
    return np.r_[delta*x, -delta*x, np.asarray(amp)[:,None]*u[None,:], -np.asarray(amp)[:,None]*u[None,:]]
def predict(ys,L,i,delta,amp):
    # ys are independent time-course measurements. Each row is a new population.
    d=(ys[:3]-ys[3:6])/(2*delta)
    slow=-d[0,i[2]]+2*d[0,i[1]]-d[0,i[0]]
    local=-d[0,i[2]]+2*d[1,i[2]]-d[2,i[2]]
    A=len(amp)
    obs=(ys[6:6+A,i[2]]-ys[6+A:,i[2]])
    return slow,local,obs
def compare_cpu(w,f,spectrum,food,box=COARSE,lengths=LENGTHS,H=HORIZONS,amp=AMPLITUDES,starts=STARTS,eps=EPSILON):
    m=Population(w,box,food)
    engine=Native(m,has_simd())
    center=logit(f)-logit(w.heavy)
    state,baseline=engine.trace(np.full(max(starts),center),times=list(starts))
    rows=[]
    def read(q):
        P=q.P;n=P.sum()
        return np.r_[P@m.x/n,P@m.h/n,P@m.z/n,np.log(n)]
    for pre in starts:
        init=baseline[pre]
        for L in lengths:
            u=step_plan(L,H,eps,amp)
            tt=np.add.outer(np.array([0,L,2*L]),H)
            times,indices=np.unique(tt.ravel(),return_inverse=True)
            indices=indices.reshape(tt.shape)
            series=[]
            for a in u:
                _,v=engine.trace(center+a,init,times)
                series.append(np.stack([read(v[j]) for j in times]))
            slow,local,obs=predict(np.array(series),L,indices,eps,amp)
            for k,att in enumerate(amp):
                for j,timeh in enumerate(H):
                    r=dict(f=f,spectrum=spectrum,pre=pre,length=L,h=timeh,amp=att,eps=eps)
                    for l,tr in enumerate(('x','h','z','pop')):
                        r['obs_'+tr]=obs[k,j,l];r['static_'+tr]=slow[j,l]*2*att
                        r['onset_'+tr]=local[j,l]*2*att
                    r.update(shared_x=read(init)[0])
                    rows.append(r)
    return rows
def choose(k,seed):
    return envelope(k,seed)
def cpu_experiment(worldset,folder,styles=('ends','log'),f=POINTS,jobs=10,**kwargs):
    folder.mkdir(exist_ok=True,parents=True)
    plans=[(i,w,style,x) for i,w in enumerate(worldset) for style in styles for x in f]
    def run(args):
        i,w,style,x=args
        rows=compare_cpu(w,x,style,designs()[style],**kwargs)
        return [dict(world=i,**v) for v in rows]
    wall=time.perf_counter()
    with ThreadPoolExecutor(jobs) as pool:
        pieces=[]
        for i,row in enumerate(pool.map(run,plans)):
            pieces.extend(row)
            if (i+1)%(len(f)*2)==0:print('world',i+1,len(plans),round(time.perf_counter()-wall,2),flush=True)
    pd.DataFrame(pieces).to_csv(folder/'paired.csv',index=False)
    dump(folder/'worlds.csv',record(worldset))
def score(frame,model='onset',trait='x',minimum=.001):
    ref=frame['obs_'+trait].to_numpy()
    p=frame[model+'_'+trait].to_numpy()
    strong=np.abs(ref)>=minimum
    def ag(z):return np.mean(z) if len(z) else np.nan
    def rm(z):return np.sqrt(np.mean(z*z))
    r=dict(n=len(ref),strong=strong.sum(),sign=ag(ref[strong]*p[strong]>0),mass=ag(np.abs(ref)),err=ag(np.abs(ref-p)),rmse=rm(ref-p),norm=rm(ref-p)/max(1.e-14,rm(ref)),err_rel=ag(np.abs(ref-p))/max(1.e-14,ag(np.abs(ref))))
    return r
def report(d,trait='x',group=['spectrum','pre','amp'],minimum=.001):
    rows=[]
    for key,Y in d.groupby(group):
        for model in ('onset','static'):
            vals=score(Y,model,trait,minimum)
            rows.append({**dict(zip(group,key)),**vals,'model':model})
    return pd.DataFrame(rows)
if __name__=='__main__':
    s=argparse.ArgumentParser()
    s.add_argument('command',choices=['pilot','scores'])
    opts=s.parse_args()
    directory=OUT/'timing_pilot'
    if opts.command=='pilot':
        cpu_experiment(choose(3,741216),directory,jobs=int(os.environ.get('APEX_JOBS',12)))
    v=pd.read_csv(directory/'paired.csv')
    print(report(v).round(4).to_string(index=False))
