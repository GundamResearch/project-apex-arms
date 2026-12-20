"""Post hoc tests for confounding. Topology as a working correlation, no ancestral inference."""
import numpy as np, pandas as pd, re, math
from io_apex import OUT,RAW,put
def paths():
    s=(RAW/'kubo_28054263.nex').read_text()
    t=s.split('TRANSLATE',1)[1].split(';',1)[0]
    names={int(i):name for i,name in re.findall(r"(\d+)\s+'([^']+)'",t)}
    tre=s.split("TREE '",1)[1].split('=',1)[1].split('[',1)[0].strip()
    assert re.fullmatch('[0-9(),]+',tre)
    chain=[];n=0;ps={}
    for m in re.findall(r'\(|\)|\d+',tre):
        if m=='(':chain.append(n);n+=1
        elif m==')':chain.pop()
        else:ps[names[int(m)]]=tuple(chain[1:]+[n]);n+=1
    assert len(ps)==len(names)==180 and not chain
    return ps
def kin(data,mode):
    u=paths()
    p=[set(u[t]) for t in data.Taxon]
    if mode=='uniform':
        C=np.array([[len(a&b) for a in p] for b in p],float)
    elif mode.startswith('edge_'):
        h=float(mode.split('_')[1])
        # Tip ages at mid-occurrence. Internal ages are no younger than oldest child + h.
        ages={};full=pd.read_csv(RAW/'kubo_28054260.csv')
        for r in full.itertuples():
            age=(r.FAD+r.LAD)/2
            assert np.isfinite(age)
            for node in reversed(u[r.Taxon]):
                ages[node]=max(ages.get(node,-np.inf),age);age=ages[node]+h
        root=max(ages.values())+h
        C=np.array([[root-min([root]+[ages[k] for k in a&b]) for a in p] for b in p])
    else:raise ValueError(mode)
    z=np.sqrt(np.diag(C))
    C=C/z[None,:]/z[:,None]
    np.linalg.cholesky(C)
    return C
def predict(X,y,C,fit,test):
    xt=X[fit];yt=y[fit];m=len(yt)-xt.shape[1]
    results=[]
    for a in (0.,.2,.4,.6,.8,.95) if C is not None else [0.]:
        cov=(1-a)*np.eye(len(yt))+a*C[fit][:,fit] if a else np.eye(len(yt))
        A=np.linalg.solve(cov,xt)
        n=xt.T@A
        b=np.linalg.solve(n,A.T@yt)
        e=yt-xt@b
        q=np.linalg.solve(cov,e)
        dev=m*np.log(e@q/m)+np.linalg.slogdet(n)[1]+np.linalg.slogdet(cov)[1]
        p=X[test]@b
        if a:p+=a*C[test][:,fit]@q
        results.append((dev,p,b,a))
    return min(results,key=lambda v:v[0])
def permute(d,n=16384):
    # After inspecting data. Preserve clade-specific feature counts including uniform groups.
    # Frisch-Waugh-Lovell for speed. Conditional shuffle diagnostic, not an independent significance test.
    groups=d.Group.values
    x=np.c_[np.ones(len(d)),np.log(d.FC/100)]
    y=np.log((d.TL+d.MT)/d.FL).values
    rng=np.random.default_rng(633817)
    z=np.tile(d.arc.values[:,None],(1,n+1)).astype(float)
    mixed=0
    for g in sorted(set(groups)):
        mask=np.where(groups==g)[0]
        if np.ptp(z[mask,0])==0:continue
        mixed+=1
        z[mask,1:]=rng.permuted(z[mask,1:],axis=0)
    e=np.zeros_like(z);base=np.zeros(len(d));score=[];basel=[]
    for g in sorted(set(groups)):
        f=groups!=g;t=~f
        A=np.linalg.inv(x[f].T@x[f])@x[f].T
        beta=A@y[f];delta=A@z[f]
        rz=z[f]-x[f]@delta
        gamma=(rz.T@(y[f]-x[f]@beta))/np.sum(rz**2,axis=0)
        base[t]=x[t]@beta-y[t]
        e[t]=base[t,None]+(z[t]-x[t]@delta)*gamma[None,:]
        score.append(np.median(abs(e[t]),axis=0))
        basel.append(np.median(abs(base[t])))
    score=np.array(score);basel=np.asarray(basel)
    stat=(basel[:,None]-score).mean(axis=0)
    wins=(basel[:,None]>score).sum(0)
    rm=np.sqrt(np.mean(base**2))-np.sqrt(np.mean(e**2,axis=0))
    return dict(seed=633817,repetitions=n,mixed_groups=mixed,observed_macro_gain=float(stat[0]),as_large=int((stat[1:]>=stat[0]).sum()),wins=int(wins[0]),at_least_wins=int((wins[1:]>=wins[0]).sum()),pooled_rms_gain=float(rm[0]),at_least_rms=int((rm[1:]>=rm[0]).sum()),permuted_gain_q025_50_975=np.quantile(stat[1:],[.025,.5,.975]).tolist())
def main():
    out=OUT/'observations'
    d=pd.read_csv(out/'limb_cases.csv').query("split!='time100'").copy()
    source=pd.read_csv(RAW/'kubo_28054260.csv')
    d['imputed']=source.iloc[d.row-2,-1].fillna('').eq("FC, estimated").values
    d['age']=(d.FAD+d.LAD)/2
    d.to_csv(out/'limb_panel.csv',index=False)
    summary=[];cases=[]
    matrices={k:kin(d,k) for k in ['uniform','edge_1','edge_5']}
    xbase=np.c_[np.ones(len(d)),np.log(d.FC/100)]
    def run(design,base=xbase,mask=None,C=None,target=None):
        y=np.log((d.TL+d.MT)/d.FL).values if target is None else np.log(target).values
        ident=np.ones(len(d),bool) if mask is None else np.asarray(mask)
        for group in sorted(set(d.Group)):
            test=(d.Group.values==group)&ident
            if sum(test)==0:continue
            train=(d.Group.values!=group)&ident
            for k in (0,1):
                X=np.c_[base,d.arc] if k else base
                _,p,b,a=predict(X,y,C,train,test)
                er=p-y[test];tt=d[test]
                summary.append(dict(design=design,group=group,with_foot=k,correlation=a,n_train=int(sum(train)),n_test=int(sum(test)),size_exponent=b[1],foot_shift=b[-1] if k else 0,median_abs_log=np.median(abs(er)),rms_log=np.sqrt(np.mean(er**2))))
                for row,pr,e in zip(tt.itertuples(),p,er):
                    cases.append(dict(design=design,with_foot=k,taxon=row.Taxon,row=row.row,group=group,predicted=np.exp(pr),observed=np.exp(pr-e),log_error=e))
    run('reference')
    run('drop_estimates',mask=~d.imputed)
    run('estimate_indicator',base=np.c_[xbase,d.imputed.astype(int)])
    run('allow_curvature',base=np.c_[xbase,xbase[:,1]**2])
    run('occurrence_time',base=np.c_[xbase,d.age/100])
    run('use_FL',base=np.c_[np.ones(len(d)),np.log(d.FL/500)])
    run('tibia_only',target=d.TL/d.FL)
    run('metatarsus_only',target=d.MT/d.FL)
    run('distal_length',target=d.TL+d.MT)
    for key,c in matrices.items():run(key,C=c)
    for key,c in matrices.items():run(key+'_observed',C=c,mask=~d.imputed)
    change=xbase.copy()
    repl=pd.read_excel(RAW/'pone.0223698.s004.xlsx',engine='openpyxl')
    row=repl[repl.Taxa=='Tyrannosaurus_rex'].iloc[0]
    change[d.Taxon=='Tyrannosaurus_rex',1]=math.log(row.FC/100)
    run('rex_alternate_FC',base=change)
    tab=pd.DataFrame(summary)
    tab.to_csv(out/'limb_stress.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'limb_stress_cases.csv',index=False)
    z=tab.pivot(index=['design','group'],columns='with_foot',values=['median_abs_log','rms_log']).reset_index()
    z.columns=['design','group','m0','m1','r0','r1']
    res=[]
    for key,panel in z.groupby('design'):
        r=panel[panel.group=='Tyrannosauroidea'].iloc[0]
        res.append(dict(design=key,groups=len(panel),win_median=int((panel.m1<panel.m0).sum()),win_RMS=int((panel.r1<panel.r0).sum()),avg_median_gain=(panel.m0-panel.m1).mean(),tyr_size=r.m0,tyr_foot=r.m1))
    compact=pd.DataFrame(res)
    compact.to_csv(out/'limb_robustness.csv',index=False)
    print(compact.round(4).to_string(index=False))
    data=permute(d)
    print(data)
    put(out/'limb_perm.json',data)
if __name__=='__main__':main()
