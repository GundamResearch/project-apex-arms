"""BG2. Estimate separately the return to having elongated arms and to deploying them."""
from purchase import *
def collect(case):
    arrays=[];meta=[]
    for start in range(0,D,8):
        f=PANEL/f'{case}_{start:03d}.npz'
        h=get(f.with_suffix('.json'))
        assert h['sha']==sha(f)
        with np.load(f) as w:arrays.append(w['values'])
        meta.append(h)
    return np.concatenate(arrays),meta
def run():
    table=[];batches=[];rows=[];stats=[]
    for c in CONFIG:
        a,meta=collect(c)
        stats+=meta
        for m,(name,ref,*info) in enumerate(MOVES):
            base=[v[0] for v in MOVES].index(ref)
            on=a[:,:,m,0];off=a[:,:,m,1];parent=a[:,:,base,0];parentoff=a[:,:,base,1]
            use=on[:,:,31]-off[:,:,31]
            gain=on[:,:,31]-parent[:,:,31]
            cost=off[:,:,31]-parentoff[:,:,31]
            assert abs(gain-cost-use+parent[:,:,31]-parentoff[:,:,31]).max()<1.e-9
            trial=on[:,:,4]
            v=dict(fit=on[:,:,31],use=use,net=gain,disabled=cost,use_interaction=gain-cost,use_kg=on[:,:,6]-off[:,:,6],
                   net_kg=on[:,:,6]-parent[:,:,6],net_need=on[:,:,29]-parent[:,:,29],hold=on[:,:,12],pull=on[:,:,14],
                   benefit_kills=on[:,:,5]-off[:,:,5],harm=on[:,:,8]-off[:,:,8],outside=on[:,:,11],eligible=on[:,:,10],
                   contact_rate=on[:,:,12]/np.maximum(trial,1.e-8),scaled_depth=on[:,:,18]/np.maximum(trial,1.e-8),
                   score=on[:,:,17],need=on[:,:,29],injury=on[:,:,8],press=on[:,:,13]/np.maximum(trial,1.e-8))
            b=dict(case=c,variant=name,reference=ref)
            z=b.copy();means={};ses={}
            for k,x in v.items():
                y=x.mean(1);se=x.std(1,ddof=1)/np.sqrt(BATCH)
                z.update({k:y.mean(),k+'_MCSE':np.sqrt(np.sum(se**2))/D,k+'_positive':(y>0).sum(),k+'_clear':(y>2.365*se).sum(),
                          k+'_lost':(y< -2.365*se).sum(),k+'_q05':np.quantile(y,.05),k+'_q95':np.quantile(y,.95),k+'_max':y.max()})
                means[k]=y;ses[k]=se
            for i in range(D):rows.append(dict(**b,setting=i,**{k:x[i] for k,x in means.items()},**{k+'_MCSE':x[i] for k,x in ses.items()}))
            table.append(z)
            for onoff,h in [('use',on),('off',off)]:batches.append(dict(**b,treatment=onoff,**dict(zip(STATS,h.mean((0,1))))))
    q=pd.DataFrame(table)
    q.to_csv(LOC/'effects.csv',index=False)
    pd.DataFrame(rows).to_csv(LOC/'by_setting.csv.gz',index=False,compression=dict(method='gzip',compresslevel=5,mtime=0))
    pd.DataFrame(batches).to_csv(LOC/'performance.csv',index=False)
    print(pd.DataFrame(stats)[['trials','steps','seconds']].sum())
    print(q.query('variant in ("root","long50","both50","mobile")')[['case','variant','use','use_MCSE','net','net_MCSE','net_clear','net_lost','hold','use_kg','scaled_depth']].round(5).to_string(index=False))
if __name__=='__main__':run()