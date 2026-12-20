"""Paired reciprocal resource histories. CSV records plus mass marginals for every saved state."""
from population import *
from native import Native,has_simd
from io_apex import OUT,Path,sha,dump,get,put,utc
from dataclasses import asdict
import json,sys,os,time
from concurrent.futures import ThreadPoolExecutor
def marginal(m,s):
    v=s.P.reshape(m.box.shape())
    return v.sum((1,2))/v.sum()
def valley(x,p,per_kg=False,delta=np.log(2),min_share=.10,tolerance=.6):
    """Find strongest interior trough between adequately separated modes.
    Return trough index, pair, relative depth (1 means empty), pass flag.
    Density is per log mass by default. Probability always integrates p, even on linear axes.
    """
    w=p/np.exp(x) if per_kg else p
    peaks=1+np.flatnonzero((w[1:-1]>=w[:-2]) & (w[1:-1]>w[2:]))
    out=(-1,-1,-1,0.,0)
    for i,l in enumerate(peaks):
        for r in peaks[i+1:]:
            if x[r]-x[l]<delta-1.e-10:continue
            k=l+int(np.argmin(w[l:r+1]))
            share=p[:k].sum()+.5*p[k]
            depth=1-w[k]/min(w[l],w[r])
            if min(share,1-share)<min_share or depth<=out[3]:continue
            out=(int(l),int(r),int(k),float(depth),int(depth>=1-tolerance))
    return out
def brief(m,s):
    p=marginal(m,s);x=m.mass_grid
    l,r,k,d,b=valley(x,p);lin=valley(x,p,True)
    a=m.stats(s)
    info=dict(x=a['x'],mass_kg=a['kg'],small=a['small_share'],sd=a['sd_x'],mean_h=a['h'],mean_z=a['z'],
       ln_force=(s.P@np.log(m.v['bite_N']/F0))/s.P.sum(),number=a['number'],depth=d,split=b,depth_per_kg=lin[3],split_per_kg=lin[4],left=l,right=r,trough=k)
    for u in ['x_lo','x_hi','h_lo','h_hi','z_lo','z_hi','food_S','food_L','def_S','def_L','food_total','bite_N','turn_rel','cot_J_kg_m']:
        info[u]=a[u]
    return info
def stat_from(m,a,b):
    p,q=m.stats(a),m.stats(b)
    pr=price(by_size(m,a),by_size(m,b))
    d={k:q[k]-p[k] for k in ['x','h','z','kg','number','bite_N','turn_rel','food_S','food_L','def_S','def_L','small_share']}
    d.update(sorting=pr[0],within_low=pr[1],within_high=pr[2],L1_mass=np.sum(np.abs(marginal(m,a)-marginal(m,b)))/2)
    return d
def path_test(m,pre=100,L=70,amp=1.,times=(0,4,12,24,40,64,80,128,180,240,320,480,720),mode='coupled',return_state=False,stock_change=False):
    e=Native(m,has_simd())
    s=e.run(np.zeros(pre),mode=mode)
    post=max(times)
    magnitude=np.r_[np.full(L,-amp),np.full(L,amp),np.zeros(post)]
    seqs=[magnitude,-magnitude]
    if stock_change:seqs=[np.exp(u[:,None])*m.K()[None,:] for u in seqs]
    plus,minus=[e.trace(u,s,np.array(times)+2*L,mode)[1] for u in seqs]
    if return_state:return s,[(i,minus[i+2*L],plus[i+2*L]) for i in times]
    return [(i,stat_from(m,minus[i+2*L],plus[i+2*L])) for i in times]
def develop(args):
    i,frac,rho,moment,box,rule,armour=args
    w=replace(BASELINE,heavy=frac,response=rule)
    f=Food(11,rho,moment,armour) if rho else Food(2,0.,moment,armour)
    m=Population(w,box,f)
    e=Native(m,has_simd())
    s,tt=e.trace(np.zeros(1600),times=(120,400,800,1200))
    hist=np.stack([marginal(m,t) for t in [*tt.values(),s]])
    a=brief(m,s)
    contrast=path_test(m,times=(0,40,80,160,320,600))
    raw=dict(id=i,heavy=frac,bridge=rho,moment=moment,family=rule,armour=armour,supply_log=m.K()@np.log(m.masses)/w.stock,supply_mean=m.K()@m.masses/w.stock,TV1200=.5*np.sum(abs(hist[-1]-hist[-2])),**a)
    for t,v in contrast:
        for k in ['x','h','z','L1_mass','sorting']:raw[k+str(t)]=v[k]
    return raw,hist
def main():
    out=OUT/'exploration';out.mkdir(parents=True,exist_ok=True)
    cfg=[]
    for moment in ['log','linear']:
        for rho in [0.,.025,.05,.075,.10,.15,.2,.25,.4,.6,1.]:
            if moment=='linear' and rho==0:continue
            for frac in np.round(np.arange(.60,.85001,.005),4):
                cfg.append((len(cfg),float(frac),rho,moment,COARSE,3,'split'))
    for rule,armour in [(3,'both'),(4,'split'),(5,'split')]:
        for rho in [0.,.10,.25,1.]:
            for frac in np.round(np.arange(.60,.85001,.01),4):
                cfg.append((len(cfg),float(frac),rho,'log',COARSE,rule,armour))
    meta=dict(n=len(cfg),world=asdict(BASELINE),box=asdict(COARSE),times=[120,400,800,1200,1600],utc=utc(),cpus=int(os.environ.get('APEX_JOBS',12)),purpose='development only',phase=0)
    start=time.perf_counter()
    allrows=[];hists=[]
    # warm immutable anatomy caches before dispatch
    Population(BASELINE,COARSE)
    with ThreadPoolExecutor(meta['cpus']) as ex:
        for i,(raw,hist) in enumerate(ex.map(develop,cfg)):
            allrows.append(raw);hists.append(hist)
            if len(allrows)%100==0 or i+1==len(cfg):
                dump(out/'baseline.csv',allrows)
                np.save(out/'histories.npy',np.stack(hists))
                meta.update(seconds=time.perf_counter()-start,phase=i+1)
                put(out/'log.json',meta)
                print(i+1,round(meta['seconds'],2),flush=True)
if __name__=='__main__':main()
