"""Time-scale transfer test with finite additive variation (protocol 14)."""
from tempo import *
SEED=4137387
BLOCKS=[83401277+1583*i for i in range(8)]
DUR=(70,280,560,1120,2240,4480)
D=R/'transfer'
def trial_list():
    main=Trial()
    for k in DUR:
        for style in ('ends','partial','log'):
            yield 'anchor',-1,-1,'reference',replace(main,style=style,duration=k),1024 if style=='ends' else 512,32
    alternatives={
        'four_pairs':replace(main,rule=Scheme(components=4)),
        'sixtyfour_pairs':replace(main,rule=Scheme(components=64)),
        'no_new':replace(main,rule=Scheme(new_ratio=0.)),
        'slow_input':replace(main,rule=Scheme(new_ratio=.0001)),
        'fast_input':replace(main,rule=Scheme(new_ratio=.01)),
        'half_scatter':replace(main,rule=Scheme(strength=.5)),
        'twice_scatter':replace(main,rule=Scheme(strength=2.)),
        'no_residual':replace(main,rule=Scheme(residual=0.)),
        'no_initial':replace(main,rule=Scheme(initial=0.)),
        'pooled':replace(main,rule=Scheme(mode='pooled')),
        'female_limited':replace(main,rule=Scheme(mode='female')),
        'harmonic':replace(main,rule=Scheme(mode='harmonic')),
        'uniform_parent':replace(main,rule=Scheme(uniform=True)),
        'few':replace(main,scale=50),'many':replace(main,scale=250),
        'fine':replace(main,shape=(49,25,25)),
        'low':replace(main,f=.65),'high':replace(main,f=.80),
        'below':replace(main,f=.55),'above':replace(main,f=.90),
        'weak':replace(main,amp=.5),'strong':replace(main,amp=1.5),
        'long_prepare':replace(main,pre=1000),'none_prepare':replace(main,pre=0),
        'arithmetic':replace(main,style='arithmetic')
    }
    for label,c in alternatives.items():
        for k in (1120,4480):yield 'structural',-1,-1,label,replace(c,duration=k),192,32
    for b,s in enumerate(BLOCKS):
        for i,w in enumerate(envelope(3,s)):
            for style in ('ends','log'):
                yield 'envelope',b,i,'reference',replace(main,w=w,style=style,duration=4480),96,32
def main():
    case_list=list(trial_list())
    plan=[(c,n,ch) for _,_,_,_,c,n,ch in case_list]
    if 'score' not in sys.argv:launch(D,plan,SEED,14)
    t=analyze(D,plan)
    tags=pd.DataFrame([dict(group=g,block=b,world=i,scenario=tag) for g,b,i,tag,*_ in case_list])
    t=pd.concat([tags,t],axis=1)
    t.to_csv(D/'summary.csv',index=False)
    v=t[t.group=='anchor'].set_index(['style','duration'])
    q=t[t.group=='envelope'].pivot(index=['block','world'],columns='style',values='gap')
    q['difference']=q.ends-q.log
    q.to_csv(D/'worlds.csv')
    x=v.loc['ends',4480]
    d=dict(I1=bool(abs(v.loc['ends',70].gap)<.05 and x.gap>.25),
           I2=bool(x.gap-v.loc['log',4480].gap>.20 and x.late_a_x_half<-.2 and x.late_N_half>x.early_N_half),
           I3=bool(q.ends.mean()>.05 and q.difference.mean()>.02))
    for k in q:
        y=q[k]
        d[k]=dict(mean=y.mean(),median=y.median(),p10=y.quantile(.1),p90=y.quantile(.9),positive=int((y>0).sum()),ties=int((y==0).sum()),negative=int((y<0).sum()),
            se_block=y.groupby('block').mean().sem())
    put(D/'decisions.json',d)
    print(v[['n','early','late','gap','se','late_N_half','late_a_x_half','early_a_x_half','diff_a_x_post']].round(4).to_string())
    print(d)
if __name__=='__main__':main()