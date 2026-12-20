"""Out-of-group and across-time transfer diagnostics for a distal limb scaling proxy."""
from io_apex import OUT,RAW,put
import numpy as np
import pandas as pd
def evaluate(d,train,test,label):
    tx=d[train];te=d[test].copy()
    x=np.c_[np.ones(len(d)),np.log(d.FC/100),d.arc]
    y=np.log((d.TL+d.MT)/d.FL).values
    te['split']=label
    te['ratio']=np.exp(y[test])
    te['out_fc']=~te.FC.between(tx.FC.min(),tx.FC.max())
    te['outside_same_foot_fc']=[not tx[tx.arc==r.arc].FC.min()<=r.FC<=tx[tx.arc==r.arc].FC.max() for r in te.itertuples()]
    summaries=[]
    for j,s in enumerate(['flat','size','foot'],1):
        X=x[:,:j]
        coeff,_,rank,_=np.linalg.lstsq(X[train],y[train],rcond=None)
        assert rank==j
        pred=X[test]@coeff
        te[s]=np.exp(pred)
        te['err_'+s]=pred-y[test]
        errors=te['err_'+s].values
        a=np.r_[coeff,[0.]*(3-j)]
        summaries.append(dict(split=label,model=s,train=len(tx),arcs=int(tx.arc.sum()),test=len(te),outside_fc=int(te.out_fc.sum()),outside_same_foot=int(te.outside_same_foot_fc.sum()),intercept=a[0],fc_exponent=a[1],mass_exponent=a[1]/2.754,foot_shift=a[2],median_absolute_log_error=np.median(abs(errors)),mean_absolute_log_error=abs(errors).mean(),rms_log_error=np.sqrt((errors**2).mean()),median_error=np.median(errors)))
    return te,summaries
def main():
    dest=OUT/'observations';dest.mkdir(exist_ok=True,parents=True)
    s=pd.read_excel(RAW/'pone.0223698.s004.xlsx',engine='openpyxl').iloc[:,:11].dropna(subset=['FC','mass'])
    slope,intercept=np.polyfit(np.log(s.FC),np.log(s.mass),1)
    assert abs(slope-2.754)<1e-9
    df=pd.read_csv(RAW/'kubo_28054260.csv',encoding='utf-8-sig')
    df=df.rename(columns=dict(zip(df.columns[7:11],['FC','FL','TL','MT'])))
    df['row']=df.index+2
    d=df.dropna(subset=['FC','FL','TL','MT']).copy()
    d=d[(~d.Group.isin(['Sauropodomorpha','Ornithopoda'])) & (d['Foot morphology']!='Antarctometatarsus')].copy().reset_index(drop=True)
    d['arc']=(d['Foot morphology']=='Arctometatarsus').astype(int)
    d=d[['row','Taxon','Group','FAD','LAD','Specimen','FC','FL','TL','MT','arc']]
    rows=[];pred=[]
    for g in sorted(d.Group.unique()):
        z=d.Group==g
        p,t=evaluate(d,~z,z,g);rows.extend(t);pred.append(p)
    tyr='Tyrannosauroidea'
    z=d.Group==tyr
    p,t=evaluate(d,(~z)&(d.LAD>=100),z&(d.FAD<100),'time100')
    rows.extend(t);pred.append(p)
    summary=pd.DataFrame(rows)
    pairs=pd.concat(pred,ignore_index=True)
    summary.to_csv(dest/'limb_validation.csv',index=False)
    pairs.to_csv(dest/'limb_cases.csv',index=False)
    a=summary[summary.split==tyr].set_index('model')
    b=summary[summary.split=='time100'].set_index('model')
    def assess(s):
        values=s.median_absolute_log_error
        return dict(test=int(s.test.iloc[0]),train=int(s.train.iloc[0]),median_absolute_log_error=values.to_dict(),outside_within_foot_fc=int(s.outside_same_foot.iloc[0]),hypothesis=bool(values['foot']<values['size']),best=values.idxmin())
    w=summary[summary.split!='time100'].pivot(index='split',columns='model',values='median_absolute_log_error')
    result=dict(derived_mass_rows=len(s),fc_exponent=float(slope),intercept=float(intercept),eligible=len(d),groups=len(w),foot_improves=int((w.foot<w['size']).sum()),tyrannosauroidea=assess(a),time100=assess(b),b_mass=float(a.loc['foot','mass_exponent']),arc_coef=float(a.loc['foot','foot_shift']))
    put(dest/'limb_summary.json',result)
    print(result)
if __name__=='__main__':main()
