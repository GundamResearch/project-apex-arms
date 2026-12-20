"""Design A: simulated holdout only. See protocol/03_landscape.md.
Set APEX_OUTPUT to a clean destination before rerunning.
"""
from ensembles import *
from io_apex import get,put,sha,utc,dump,readcsv,ROOT
import pandas as pd
from scipy.special import logit
import argparse
FAMILIES=('ends','log','arithmetic','partial')
SEEDS=[1830041+7919*i for i in range(16)]
def worlds(block):
    return envelope(5,SEEDS[block])
def signed_effect(panel,lag=160):
    return panel[1][:,LAGS.index(lag),:,1]-panel[2][:,LAGS.index(lag),:,1]
def peak_yield(surface,index):
    h=np.max(surface,axis=1)
    return np.divide(surface[np.arange(len(h)),index],h,out=np.zeros_like(h),where=h>1.e-10)
def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>1.e-10)
def single(data):
    """One record per parameter world and spectrum. F endpoints remain in the test."""
    panel=divide(data)
    final=panel[0][:,-1]
    x=final[...,1]; sd=final[...,2]
    X=np.abs(np.gradient(x,logit(FGRID),axis=1,edge_order=1))
    fb=np.abs(np.gradient(x,FGRID,axis=1,edge_order=1))
    a0=np.abs(signed_effect(panel,0));a160=np.abs(signed_effect(panel,160))
    peak=np.argmax(a160,axis=1);ar=np.arange(len(data))
    res={'peak_now':a0.max(1),'peak_160':a160.max(1),'mean_now':a0.mean(1),'mean_160':a160.mean(1),
        'retention':ratio(a160.max(1),a0.max(1)),
        'f_now':FGRID[a0.argmax(1)],'f_best':FGRID[peak],
        'at_end':((peak==0)|(peak==len(FGRID)-1)).astype(int),
        'xpeak':x[ar,peak],'max_x':x.max(1),'min_x':x.min(1),
        'boundary_at_peak':data[ar,:,peak,10:13].max((1,2)),
        'boundary_at_prediction':data[ar,:,X.argmax(1),10:13].max((1,2)),
        'min_density':data[...,0].min((1,2)),'sd_max':sd.max(1),'sd_best':sd[ar,peak],
        'drift1200':abs(panel[0][:,-1,:,1]-panel[0][:,-2,:,1]).max(1)}
    for name,score in [('gradient',X),('fraction',fb),('spread',sd),('immediate',a0),('constant',-np.abs(FGRID[None,:]-.75)+0*x)]:
        ii=score.argmax(1)
        res['pick_'+name]=FGRID[ii]
        res['yield_'+name]=peak_yield(a160,ii)
        res['miss_'+name]=np.abs(FGRID[ii]-FGRID[peak])
    for lag in (40,80,320,600):
        a=np.abs(signed_effect(panel,lag));res[f'peak_{lag}']=a.max(1)
        res[f'mean_{lag}']=a.mean(1)
        res[f'pick_{lag}']=FGRID[a.argmax(1)]
        res[f'yield_gradient_{lag}']=peak_yield(a,X.argmax(1))
    return res
def summarise(data):
    sums={key:single(d) for key,d in data.items()}
    a=sums['ends']
    peak=a['peak_160']
    X=divide(data['ends'])[0][:,-1,:,1]
    res=dict(ends_peak=peak,ends_retention=a['retention'],gain=a['yield_gradient']-a['yield_immediate'],immediate=a['yield_immediate'],gradient=a['yield_gradient'],constant=a['yield_constant'],
           eligible=(peak>=.03),trimmed=(peak>=.03)&(a['boundary_at_peak']<=.15)&(a['boundary_at_prediction']<=.15)&(a['at_end']==0))
    for key in FAMILIES[1:]:
        b=sums[key]
        x=divide(data[key])[0][:,-1,:,1]
        res.update({key+'_peak':b['peak_160'],key+'_retention':b['retention'],
            key+'_gap':peak-b['peak_160'],key+'_ratio':ratio(peak,b['peak_160']),
            key+'_retention_wins':(a['retention']>b['retention']),
            key+'_average_wins':a['mean_160']>b['mean_160'],
            key+'_instant_wins':a['mean_now']>b['mean_now'],
            key+'_stationary_gap':np.mean(np.abs(X-x),axis=1),
            key+'_edge_ok':(a['boundary_at_peak']<=.15)&(b['boundary_at_peak']<=.15),
            key+'_f_shift':a['f_best']-b['f_best']})
    return res,sums
def evaluation(summary):
    a=summary
    eligible=a[a.eligible]
    trimmed=a[a.trimmed]
    d=dict(n=len(a),eligible=len(eligible),trimmed=len(trimmed))
    for k in FAMILIES[1:]:
        d[k]=dict(lower_peak=float((a[k+'_gap']>0).mean()),median_peak_ratio=float(a[k+'_ratio'].median()),lower_retention=float(a[k+'_retention_wins'].mean()),lower_average=float(a[k+'_average_wins'].mean()),lower_immediate_average=float(a[k+'_instant_wins'].mean()),median_shift=float(a[k+'_f_shift'].median()),median_fixed_gap=float(a[k+'_stationary_gap'].median()))
    for label,rows in [('all',a),('eligible',eligible),('trimmed',trimmed)]:
        if len(rows):
            d[label+'_yields']={k:float(rows[k].mean()) for k in ('gain','gradient','immediate','constant')}
    d['P1']=all(d[k]['lower_peak']>=.75 and d[k]['median_peak_ratio']>=1.5 for k in ('log','arithmetic'))
    d['P2']=all(d[k]['lower_retention']>=.66 for k in ('log','arithmetic'))
    d['P3']=len(eligible)>=len(a)/2 and d.get('eligible_yields',{}).get('gain',-2)>=.12 and d.get('eligible_yields',{}).get('gradient',0)>=.75
    return d
def process(folder,blocks):
    frames=[];summary=[];report=[]
    for j in blocks:
        z=folder if j<0 else folder/f'block_{j:02d}'
        a={key:read_batch(z,key) for key in FAMILIES}
        r,t=summarise(a)
        f=pd.DataFrame(r);f.insert(0,'world',range(len(f)));f.insert(0,'block',j)
        summary.append(f)
        for key in t:
            y=pd.DataFrame(t[key]);y.insert(0,'world',range(len(y)));y.insert(0,'block',j);y.insert(2,'spectrum',key)
            frames.append(y)
        report.append(dict(block=j,**evaluation(f)))
    z=pd.concat(summary,ignore_index=True)
    z.to_csv(folder/'scores.csv',index=False)
    pd.concat(frames,ignore_index=True).to_csv(folder/'by_spectrum.csv',index=False)
    combined=evaluation(z)
    put(folder/'scores.json',dict(all_blocks=combined,blocks=report))
    print(json.dumps(combined,indent=1))
def simulate(block):
    out=OUT/'landscape'/f'block_{block:02d}'
    save_batch(out,worlds(block),designs(),batch=8)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['pilot','run','analyse'])
    parser.add_argument('--first',type=int,default=0);parser.add_argument('--stop',type=int,default=len(SEEDS))
    opt=parser.parse_args()
    if opt.task=='pilot':process(OUT/'pilot',[-1])
    elif opt.task=='run':
        for j in range(opt.first,opt.stop):
            print('block',j,'UTC',utc(),flush=True);simulate(j)
    else:process(OUT/'landscape',list(range(len(SEEDS))))
