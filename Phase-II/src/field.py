"""N. Leave-one-predator-out comparison with electivity ranks (no site pooling beyond Table S2)."""
from io_apex import *
import numpy as np, pandas as pd, pymupdf
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
D=OUT/'field'
SPECIES={'Cheetah':'Acinonyx jubatus','Leopard':'Panthera pardus','Lion':'Panthera leo',
         'Spotted Hyaena':'Crocuta crocuta','Wild dog':'Lycaon pictus'}
def masses():
    vals=[]
    with pymupdf.open(RAW/'ECE3-10-7094-s001.pdf') as pdf:
        for i in [4,5,6]:
            words=pdf[i].get_text('words')
            for x,y,*_ in words:
                if x>=25:continue
                row=[a for a in words if abs(a[1]-y)<2.0 and a[0]<200]
                row.sort(key=lambda w:w[0])
                sp=' '.join(a[4] for a in row if a[0]<150)
                if sp in SPECIES.values():
                    kg,=[float(a[4]) for a in row if 150<=a[0]<190]
                    vals.append(dict(species=sp,page=i+1,y_pt=round(y,2),mass_kg=kg))
    z=pd.DataFrame(vals)
    dump(D/'source_masses.csv',vals)
    assert set(z.species)==set(SPECIES.values())
    return z.groupby('species').mass_kg.median()
def field():
    m=masses()
    g=pd.read_excel(RAW/'pone.0101054.s002.xlsx',header=None)
    rows=[]
    for j,(name,taxon) in enumerate(SPECIES.items()):
        index=2+3*j
        assert g.iloc[0,index].strip()==name
        for i in range(2,len(g)):
            x=pd.to_numeric(g.iloc[i,index+1],errors='coerce')
            if pd.isna(x):continue
            n=int(g.iloc[i,index+2])
            kg=float(g.iloc[i,1])
            assert 0<kg and n>0 and -1.00001<=x<=1.00001
            rows.append(dict(name=name,source_row=i+1,sp=taxon,kg=m[taxon],prey=g.iloc[i,0].strip(),
                             prey_kg=kg,r=kg/m[taxon],electivity=float(x),n=n))
    return pd.DataFrame(rows)
def V(r,delta=0.):
    a=np.log(r/.105)-delta
    b=delta-np.log(r/.96)
    return expit(2.9*(2/3)*a)*expit(2.65*(2/3)*b)
def rho(y,c):
    # Last axis is prey. Compute every candidate with average ties.
    a=rankdata(c,axis=-1);b=rankdata(y)
    a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean()
    return (a@b)/np.sqrt((a*a).sum(axis=-1)*(b@b))
def best(shift,perf):
    ii=np.flatnonzero(perf>=perf.max()-1e-12)
    return min(ii,key=lambda i:(abs(i-len(shift)//2),i))
def score():
    D.mkdir(parents=True,exist_ok=True)
    f=field();shift=np.linspace(-np.log(10),np.log(10),401);shift[200]=0.
    f['capture']=V(f.r)
    groups=list(f.groupby('name',sort=False));profiles=[]
    for pred,g in groups:
        c=V(g.r.values,shift[:,None]);y=g.electivity.values
        p=rho(y,c)
        for idx in (0,200,400):
            assert abs(spearmanr(y,c[idx]).statistic-p[idx])<1.e-12
        profiles.append(p)
    profiles=np.array(profiles)
    b=best(shift,profiles.mean(0))
    df=pd.DataFrame(profiles.T,columns=list(SPECIES))
    df.insert(0,'log_shift',shift);df.to_csv(D/'shift_profile.csv',index=False)
    f['pooled']=V(f.r,shift[b]);rows=[]
    for j,(pred,g) in enumerate(groups):
        i=best(shift,np.delete(profiles,j,axis=0).mean(0))
        p=best(shift,profiles[j])
        f.loc[g.index,'test_shift']=shift[i]
        f.loc[g.index,'out_of_sample']=V(g.r,shift[i])
        for name,u in [('all',g),('reference_range',g[g.r.between(.105,.96)]),('n>=3',g[g.n>=3])]:
            row=dict(predator=pred,kg=g.kg.iloc[0],subset=name,prey=len(u),ratio_min=u.r.min(),ratio_max=u.r.max(),
                     held_out_shift=shift[i],own_shift_exploratory=shift[p])
            if len(u)>=5 and u.electivity.nunique()>1:
                y=u.electivity
                for k,a in [('original',V(u.r)),('large',u.r),('small',-u.r),('fixed65',V(u.prey_kg/65.)),
                        ('test',V(u.r,shift[i])),('pooled',V(u.r,shift[b])),('own',V(u.r,shift[p]))]:row[k]=rho(y,a)
                row['gain']=row['test']-row['original']
            rows.append(row)
    f.to_csv(D/'records.csv',index=False)
    frame=pd.DataFrame(rows);frame.to_csv(D/'statistics.csv',index=False)
    a=frame.query('subset=="all"')
    d=dict(n=len(f),n_prey=int(f.source_row.nunique()),positive=int((a.original>0).sum()),median=float(a.original.median()),
       mean=float(a.original.mean()),mean_out=float(a.test.mean()),gain=float(a.gain.mean()),pooled_log_shift=float(shift[b]),scale=float(np.exp(shift[b])))
    d.update(N1=d['positive']>=4 and d['median']>.30,N2=d['gain']>.10)
    put(D/'decisions.json',d)
    print(frame.round(3).to_string(index=False));print(d)
if __name__=='__main__':score()
