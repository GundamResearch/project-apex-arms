"""Release tables built from archived arrays. No sampling or model changes."""
from io_apex import *
from pathlib import Path
import pandas as pd,numpy as np,math
from itertools import product
PANEL=OUT/'ecosystem/worlds'
RELEASE=OUT/'release'
OBS=RELEASE/'observations'
SUP=RELEASE/'synthesis'
SUP.mkdir(exist_ok=True,parents=True)
R0=7206.495718438044
def raw(key):return pd.read_csv(OBS/(key+'.csv.gz'))
def file(key):return pd.read_csv(SUP/(key+'.csv'))
def save(key,q):q.to_csv(SUP/(key+'.csv'),index=False,lineterminator='\n',float_format='%.16g')
def table0(p):return pd.read_csv(PANEL/(p+'.csv'))
def values(name=None):
    x=pd.read_csv(OBS/'estimates.csv')
    return x[x.panel==name] if name else x
def branches():
    r=raw('BK');u=values('BK')
    x=u.pivot(index='setting',columns='outcome',values='estimate');x.index=x.index.astype(int)
    ni=u.pivot(index='setting',columns='outcome',values='n');ni.index=ni.index.astype(int)
    block=table0('branches/cells')
    z=block[['block','food','regime','guild','branch','edge_focal_mass_hi','edge_focal_head_hi','F_occupied','F_alive_steps',
       'F_clamped','F_abandon','F_matching','F_strong_arm','F_coverage','F_use','F_short_arm','joint_absolute_head','joint_absolute_neck','joint_absolute_tooth']].join(x,how='inner')
    z['adult_present']=ni['focal.L'];z['recruited']=(z.end*128).astype(int)
    z['cell']=z.index
    z['joint']=0;z['joint_members']=0
    for i,b in r.groupby('cell'):
        d=z.loc[i]
        assert len(b)==128 and b.seed.nunique()==128 and d.recruited==(b.end>0).sum()
        for key in ['food','regime','guild','branch']:assert (b[key]==d[key]).all()
        t=b['focal.n']
        joint=(b.end>0)&(b['focal.L']>=t*1.25)&(b['focal.A']>=t*1.2)&(b['focal.G']>t)&(t>0)
        z.at[i,'joint']=int(joint.sum())
        for k in ['focal.L','focal.A','focal.kg_body','absolute','focal.learn','focal.retain']:
            assert abs((b[k]/t.replace(0,np.nan)).mean()-x.loc[i,k])<1.e-8
        z.at[i,'joint_members']=t[joint].sum()
    assert len(z)==84
    assert z.at[587,'joint']==1 and z.at[587,'recruited']==126
    save('community',z)
    f=z[(z.guild=='HR')&(z.branch=='all')]
    assert len(f)==12 and (f['focal.L']<1).all()
    print(f[['cell','recruited','joint','joint_members','F_strong_arm','edge_focal_mass_hi','edge_focal_head_hi','F_clamped']].round(4).to_string(index=False))
def profiles():
    b=PANEL/'branches'
    plan=get(b/'plan.json')
    j=587
    x=raw('BK').query('cell==587').set_index('rep')
    p=b/'p0195.npz';h=get(p.with_suffix('.json'))
    assert sha(p)==h['sha'] and h['cells']==[585,586,j]
    z=np.load(p)
    tr=z['trend'][-128:].astype('f8')
    ad=z['adult'][-128:];end=z['terminal'][-128:]
    assert np.all(end.sum(1)[:,0]==x['end'])
    assert np.all(tr[:,-1,0]==x['focal.n'])
    q=plan['history']
    adult=pd.DataFrame(ad,columns=plan['columns'])
    A=adult[~(adult['focal.n']==0)]
    v=A['focal.n'];rar=(A['focal.L']>=1.25*v)&(A['focal.A']>=1.2*v)&(A['focal.G']>v)&x.loc[A.index,'end'].gt(0)
    short=(A['focal.L']/v).idxmin()
    gain=(A['focal.learn']/v).idxmax()
    rare=rar.index[rar].item()
    extinct=x.index[x.end==0].min()
    ordinary=x.index[0]
    chosen=[ordinary,rare,short,gain,extinct]
    assert len(set(chosen))==5
    detail=[];path=[];regions=[]
    for i in range(len(x)):
        a=adult.iloc[i];assert a['focal.n']==tr[i,-1,0]
        for key in q[:60]:np.testing.assert_allclose(a[key],tr[i,-1,q.index(key)],rtol=1.e-6,atol=1.e-5)
        n=a['focal.n']
        code=['first','joint','shortest','highest_gain','loss'][chosen.index(i)] if i in chosen else ''
        seed=int(x.loc[i,'seed'])
        info=dict(cell=j,rep=i,seed=seed,display=code)
        fate=dict(zip(plan['fate'],z['fate'][256+i,0].tolist()))
        row=info|dict(recruits=int(x.loc[i,'end']),adults=int(n),active_steps=fate['alive_steps'],max_regions=fate['peak_range'])
        for k in ['kg_body','L','A','G','J','learn','retain','social','coverage','strong_arm','short_arm','head','neck','tail','nflex','crown','curve','girth','arc','loft','sight','scent','carrion','prefer','persist','detour','hind','depth','caudal','kill','held','indirect','fresh','shared']:
            row[k]=a['focal.'+k]/n if n else math.nan
        row['absolute']=x.loc[i,'absolute']/n if n else math.nan
        for group,label in [('rival','R'),('grazer','S'),('browser','B')]:
            count=a[group+'.n']
            row[label+'_adults']=count
            row[label+'_kg']=a[group+'.kg_body']/count if count else math.nan
        detail.append(row)
        for k,tick in enumerate(plan['ticks']):
            fields=dict(zip(q,tr[i,k]))
            for key in q:
                g,which=key.split('.')
                if which=='n' or g=='food':continue
                den=fields[g+'.n'];fields[key]=fields[key]/den if den else math.nan
            path.append(info|dict(update=tick+1)|fields)
        for region,s in zip(plan['regions'],end[i]):
            regions.append(info|dict(region=region,**dict(zip(['focal','rival','grazer','browser'],s.tolist()))))
    save('profiles',pd.DataFrame(detail));save('trajectories',pd.DataFrame(path));save('regions',pd.DataFrame(regions))
    out=pd.DataFrame(detail).loc[chosen,['display','rep','seed','adults','recruits','active_steps','kg_body','L','A','G','learn','strong_arm','head','neck','crown']]
    print(out.round(4).to_string(index=False))
    put(SUP/'source.json',dict(array=p.relative_to(ROOT).as_posix(),sha256=sha(p),columns=plan['columns'],trajectory=plan['history'],
          updates=[k+1 for k in plan['ticks']],selection=list(map(int,chosen)),selected_after_inspection=True))
def comparison():
    x=raw('CC_main');counts=[]
    for i,b in x.groupby('cell'):
        assert len(b)==4096 and b.seed.nunique()==4096
        names=list(x.columns[4:])
        counts.append(dict(cell=i,angle=40 if i<2 else 60 if i<4 else 70,setting=b.setting.iloc[0],n=len(b),
                     **{n:int((b[n]>0).sum()) for n in names}))
    a=pd.DataFrame(counts)
    save('interference',a)
    expanded=a.iloc[2:]
    report=values('CC_main').query("setting=='expanded'").set_index('question')
    for key,s in [('access','whole_blocked'),('total','silent_enabled'),('information','disabled_enabled')]:
        assert np.isclose((expanded.whole_enabled-expanded[s]).sum()/16384,report.loc[key].estimate)
    d=raw('CT');summary=[]
    for k,b in d.groupby('setting'):
        ok=b.groupby('pair')[['first0','first1']].min().min(axis=1)>=6
        eligible=b.loc[b.pair.isin(ok.index[ok])]
        r=values('CT').query("outcome=='eligible'")
        r=r[r.setting==k].set_index('question')
        assert (r.n==ok.sum()).all()
        for i,j in product(range(2),repeat=2):
            a,b1,c=[(eligible[f'd{q}r{i}f{j}']>0).sum() for q in range(3)]
            row=r.loc[f'r{i}f{j}']
            assert abs(row.estimate-(b1-a)/len(eligible))<1.e-12
            summary.append(dict(setting=k,resident=i,future=j,directions=len(eligible),eligible=ok.sum(),attempts=len(ok),
                     d0=a,d1=b1,naive=c,estimate=row.estimate,low=row.low,high=row.high))
    save('cross',pd.DataFrame(summary))
    print(pd.DataFrame(summary).query("setting=='again'").to_string(index=False))
    x=raw('BQ');valid=x.groupby('pair')['count'].min()>=6
    b=x[x.pair.isin(valid.index[valid])];assert len(b)==15250
    output=[]
    for a in x.columns[4:]:
        output.append(dict(outcome=a,directions=len(b),persist=int((b[a]>0).sum()),mean=(b[a]>0).mean()))
    save('transplant',pd.DataFrame(output))
def run():
    branches();profiles();comparison()
    dump(SUP/'hashes.csv',[dict(file=f.name,sha256=sha(f)) for f in sorted(SUP.iterdir()) if f.suffix in ('.csv','.json') and f.name!='hashes.csv'])
if __name__=='__main__':run()
